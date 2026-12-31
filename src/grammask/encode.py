"""Rewriting a schema into the few constructs that hosted APIs understand.

OpenAI and Anthropic compile a schema on their side, but only a subset of JSON
Schema: closed objects, lists of one kind, ``anyOf``, ``$ref`` and scalars.  This
module expresses everything else in those terms, together with a function that
turns a reply back into the value the original schema describes:

* a map with arbitrary keys becomes a list of key/value pairs;
* a tuple becomes an object with numbered properties;
* a property that must not be left out, but may be missing, becomes nullable;
* ``allOf``, ``oneOf``, ``not`` and ``if`` are multiplied out into alternatives;
* recursion, where it is not allowed, is written out to a fixed depth.

No constraint is dropped here.  What cannot be said in the result is listed in
``late`` and checked on the decoded value; what a provider will not enforce is
the business of ``providers.py``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from typing import Any

from . import numbers as nums
from . import regex as rx
from .errors import UnsupportedError, ViolationError
from .formats import FORMATS
from .regex import ANYTHING, Regex
from .schema import TRUE, Arr, Bool, Null, Num, Obj, Schema, Shape, Str, Term

Decode = Callable[[Any], Any]
Coded = tuple[dict, Decode]

MAX_WORDS = 50  # up to this many values are written out as an enum

_UNIQUE = "grammask:uniqueItems"  # stands in for uniqueItems, which no grammar can track
_KINDS = {
    "number": ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"),
    "string": ("minLength", "maxLength", "pattern", "format"),
    "array": ("items", "prefixItems", "additionalItems", "minItems", "maxItems", _UNIQUE),
    "object": (
        "properties", "required", "additionalProperties", "patternProperties", "propertyNames",
        "minProperties", "maxProperties",
    ),
}  # fmt: skip
_COMBINING = {
    "$ref", "allOf", "anyOf", "oneOf", "not", "if", "dependentRequired", "dependentSchemas",
    "dependencies",
}  # fmt: skip
_CONSTRAINTS = _COMBINING | {"type", "enum", "const"} | {k for ks in _KINDS.values() for k in ks}
_NOTED = {  # legal keywords that say nothing about which values are valid
    "title", "description", "default", "examples", "example", "deprecated", "readOnly",
    "writeOnly", "$comment", "$schema", "$id", "$anchor", "$dynamicAnchor", "$defs", "definitions",
    "then", "else", "contentEncoding", "contentMediaType", "contentSchema", "discriminator",
}  # fmt: skip
_REFUSED = {
    "contains", "minContains", "maxContains", "unevaluatedItems", "unevaluatedProperties",
    "$dynamicRef", "$recursiveRef",
}  # fmt: skip


def _same(value: Any) -> Any:
    return value


def type_of(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (list, dict)):
        return "array" if isinstance(value, list) else "object"
    return "integer" if value == int(value) else "number"


def hint(node: dict, **facts: Any) -> None:
    """Tell the model about something the schema itself no longer says."""
    text = ", ".join(f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in facts.items())
    node["description"] = f"{node.get('description', '')}\n\n{{{text}}}".strip()


class Encoder:
    def __init__(self, document: Any, *, optional: bool, recursion: bool, depth: int):
        self.optional = optional  # may an object leave properties out?
        self.recursion = recursion
        self.depth = depth
        self.notes: list[str] = []  # valid values that can no longer be returned
        self.late: list[str] = []  # constraints that only the decoded value shows
        self.source = Schema(self._clean(document, "$"))
        self._defs: dict[str, dict] = {}
        self._decoders: dict[str, Decode] = {}
        self._names: dict[tuple[str, int], str] = {}
        if coded := self._schema(self.source.document, "$", 0):
            self.schema, self.decode = self._as_root(*coded)
            self._target = Schema(self.schema)
        if coded is None or self._target.root not in self._target.satisfiable:
            raise UnsupportedError("only endless or impossible documents fit this schema")

    def _as_root(self, node: dict, decode: Decode) -> Coded:
        if "$ref" in node:
            node = {**self._defs[node["$ref"].rpartition("/")[2]], **_about(node)}
        self.wrapped = node.get("type") != "object"
        if self.wrapped:  # OpenAI wants an object at the top, and so do tools
            node, inner = _closed({"value": node}), decode

            def decode(reply: Any) -> Any:
                return inner(reply["value"])

        used: dict[str, dict] = {}
        todo = [node]
        while todo:
            for ref in _refs(todo.pop()):
                name = ref.rpartition("/")[2]
                if name not in used:
                    used[name] = self._defs[name]
                    todo.append(used[name])
        return ({**node, "$defs": used} if used else node), decode

    # ----------------------------------------------------------- preparation

    def _clean(self, node: Any, path: str) -> Any:
        """Set aside keywords the engine refuses but a final check can handle."""
        if not isinstance(node, dict):
            return node
        out = dict(node)
        for keyword in node:
            if keyword not in _CONSTRAINTS | _NOTED | _REFUSED | {"uniqueItems"}:
                del out[keyword]
                self._note(self.notes, f"{path}: {keyword!r} is not JSON Schema and was ignored")
        if out.pop("uniqueItems", False):
            out[_UNIQUE] = True
            self._note(self.late, f"{path}: uniqueItems")
        if out.get("format", "date") not in FORMATS:
            self._note(self.notes, f"{path}: format {out.pop('format')!r} is not checked")
        for keyword in ("properties", "patternProperties", "$defs", "definitions"):
            if isinstance(out.get(keyword), dict):
                step = path if keyword == "properties" else f"{path}<{keyword}>"
                items = out[keyword].items()
                out[keyword] = {k: self._clean(v, f"{step}.{k}") for k, v in items}
        for keyword in ("allOf", "anyOf", "oneOf", "prefixItems"):
            if isinstance(out.get(keyword), list):
                out[keyword] = [self._clean(v, path) for v in out[keyword]]
        for keyword, step in (("items", "[]"), ("additionalProperties", ".*")):
            out |= {keyword: self._clean(out[keyword], path + step)} if keyword in out else {}
        return out

    @staticmethod
    def _note(notes: list[str], text: str) -> None:
        if text not in notes:
            notes.append(text)

    # --------------------------------------------------------------- schemas

    def _term(self, term: Term, path: str, level: int) -> Coded | None:
        if not term:
            raise UnsupportedError(f"{path} accepts any JSON value, and hosted APIs need a type")
        if len(term) == 1:
            kind, body = self.source.atoms[next(iter(term))]
            if kind == "schema":
                return self._schema(body, path, level)
        return self._shapes(self.source.shapes(term), path, level)

    def _schema(self, body: Any, path: str, level: int) -> Coded | None:
        """The encoding of one subschema; None if no (finite) value fits it."""
        if body is False:
            return None
        term = self.source.term(body)
        if not term:
            return self._term(term, path, level)
        used = _CONSTRAINTS.intersection(body)
        coded: Coded | None
        if used == {"$ref"}:
            coded = self._ref(body["$ref"], path, level)
        elif used == {"allOf"} and len(body["allOf"]) == 1:
            coded = self._schema(body["allOf"][0], path, level)
        elif used == {"anyOf"} or (used == {"oneOf"} and self._disjoint(body["oneOf"])):
            branches = next(iter(used))
            coded = self._union([self._schema(s, path, level) for s in body[branches]])
        elif used & _COMBINING:
            coded = self._shapes(self.source.shapes(term), path, level)
        elif "enum" in used or "const" in used:
            values = body["enum"] if "enum" in used else [body["const"]]
            if any(isinstance(v, (list, dict)) for v in values):
                coded = self._shapes(self.source.shapes(term), path, level)
            else:
                coded = self._values([v for v in values if self.source.accepts(v, term)])
        else:
            coded = self._typed(body, used, path, level)
        if coded is None:
            return None
        about = _about(body)
        if "default" in body:
            hint(about, default=body["default"])
        return _describe(coded[0], about), coded[1]

    def _disjoint(self, branches: list) -> bool:
        terms = [self.source.term(s) for s in branches]
        return all(self.source._surely_empty(a | b) for i, a in enumerate(terms) for b in terms[:i])

    def _typed(self, body: dict, used: set[str], path: str, level: int) -> Coded | None:
        if "type" in body:
            types = [body["type"]] if isinstance(body["type"], str) else list(body["type"])
        else:
            types = [kind for kind, keywords in _KINDS.items() if used.intersection(keywords)]
            if len(types) != 1:
                raise UnsupportedError(f"{path} has no type, and hosted APIs need one")
            note = f"{path}: no type is given, so only values of type {types[0]!r} are returned"
            self._note(self.notes, note)
        if "number" in types and "integer" in types:
            types.remove("integer")
        coded: list[Coded | None] = []
        for kind in dict.fromkeys(types):
            if kind == "array":
                if items := self.source._array(body):
                    coded.append(self._array(items, path, level, _UNIQUE in body))
            elif kind == "object":
                if members := self.source._object(body):
                    coded.append(self._object(members, path, level))
            else:
                keywords = _KINDS.get("number" if kind == "integer" else kind, ())
                node = {"type": kind, **{k: body[k] for k in keywords if k in body}}
                if self.source.shapes(self.source.term(node)):  # not minimum 3, maximum 2
                    coded.append((node, _same))
        return self._union(coded)

    def _values(self, values: list) -> Coded | None:
        by_type: dict[str, list] = {}
        for value in values:
            by_type.setdefault(type_of(value), []).append(value)
        if "number" in by_type:
            by_type["number"] += by_type.pop("integer", [])
        nodes = [
            {"type": kind} if kind == "null" else {"type": kind, "enum": list(dict.fromkeys(some))}
            for kind, some in by_type.items()
        ]
        return self._union([(node, _same) for node in nodes])

    def _union(self, options: Iterable[Coded | None]) -> Coded | None:
        coded = [option for option in options if option is not None]
        if len(coded) < 2:
            return coded[0] if coded else None
        nodes = [node for node, _ in coded]
        if all(decode is _same for _, decode in coded):
            if all(node.keys() == {"type"} and isinstance(node["type"], str) for node in nodes):
                return {"type": list(dict.fromkeys(node["type"] for node in nodes))}, _same
            return {"anyOf": nodes}, _same

        def decode(value: Any) -> Any:
            target = self._target
            problem = ViolationError("$", "fits none of the alternatives")
            for node, inner in coded:
                if target.accepts(value, target.term(node)):
                    try:
                        return inner(value)
                    except ViolationError as error:
                        problem = error
            raise problem

        return {"anyOf": nodes}, decode

    def _ref(self, ref: str, path: str, level: int) -> Coded | None:
        target = self.source._resolve(ref)
        looping = not self.recursion and self._loops(ref)
        if looping:
            level += 1
            if level > self.depth:
                note = f"{path}: nesting stops at {self.depth} levels of {ref!r}"
                self._note(self.notes, note)
                return None
        key = (ref, level if looping else 0)
        if key not in self._names:
            stem = re.sub(r"[^A-Za-z0-9_-]", "_", ref.rpartition("/")[2].strip("#")) or "root"
            name = stem = f"{stem}_{level}" if looping else stem
            taken = set(self._names.values())
            while name in taken:
                name += "_"
            self._names[key] = name
            coded = self._schema(target, path, level)
            if coded is None:
                self._names[key] = ""
            else:
                self._defs[name], self._decoders[name] = coded
        name = self._names[key]
        if not name:
            return None
        return {"$ref": f"#/$defs/{name}"}, lambda value: self._decoders[name](value)

    def _loops(self, ref: str) -> bool:
        seen: set[str] = set()
        todo = [ref]
        while todo:
            for found in _refs(self.source._resolve(todo.pop())):
                if found == ref:
                    return True
                if found not in seen:
                    seen.add(found)
                    todo.append(found)
        return False

    # ---------------------------------------------------------------- shapes

    def _shapes(self, shapes: Iterable[Shape], path: str, level: int) -> Coded | None:
        """Constraints that had to be combined: one alternative per shape."""
        shapes = list(shapes)
        coded: list[Coded | None] = []
        if Null() in shapes:
            coded.append(({"type": "null"}, _same))
        truths = [s.value for s in shapes if isinstance(s, Bool)]
        if truths:
            node = {"type": "boolean"} | ({"enum": truths} if len(truths) == 1 else {})
            coded.append((node, _same))
        for kind, build in ((Num, self._number), (Str, self._text)):
            if regexes := [s.regex for s in shapes if isinstance(s, kind)]:
                coded.append((build(rx.alt(*regexes), path), _same))
        for shape in shapes:
            if isinstance(shape, Arr):
                coded.append(self._array(shape, path, level))
            elif isinstance(shape, Obj):
                coded.append(self._object(shape, path, level))
        return self._union(coded)

    def _number(self, regex: Regex, path: str) -> dict:
        regex = nums.simplify(regex)
        if values := rx.words(regex, MAX_WORDS):
            return {"type": "integer", "enum": [int(v) for v in values]}
        whole = rx.is_empty(rx.both(regex, rx.negate(nums.WHOLE)))
        if regex not in (nums.JSON_NUMBER, nums.DECIMAL, nums.WHOLE_CANONICAL):
            self._note(self.late, f"{path}: combined number constraints")
        return {"type": "integer" if whole else "number"}

    def _text(self, regex: Regex, path: str) -> dict:
        if values := rx.words(regex, MAX_WORDS):
            return {"type": "string", "enum": values}
        if regex is not ANYTHING:
            self._note(self.late, f"{path}: combined text constraints")
        return {"type": "string"}

    def _array(self, shape: Arr, path: str, level: int, unique: bool = False) -> Coded | None:
        if shape.prefix:
            return self._tuple(shape, path, level)
        item = self._term(shape.rest, f"{path}[]", level) if shape.hi != 0 else None
        if item is None:  # nothing can be in it, and "[]" alone is not expressible
            return None if shape.lo else ({"type": "null"}, lambda _: [])
        node: dict = {"type": "array", "items": item[0]}
        node |= {"minItems": shape.lo} if shape.lo else {}
        node |= {"maxItems": shape.hi} if shape.hi is not None else {}

        def decode(value: list) -> list:
            out = [item[1](v) for v in value]
            if unique and len({_key(v) for v in out}) < len(out):
                raise ViolationError(path, "the items have to be unique")
            return out

        return node, decode if unique or item[1] is not _same else _same

    def _tuple(self, shape: Arr, path: str, level: int) -> Coded | None:
        if shape.lo != shape.hi or shape.lo > len(shape.prefix):
            why = "items that differ by position need a fixed length"
            raise UnsupportedError(f"{path}: {why} (set minItems and maxItems)")
        items = []
        for i, term in enumerate(shape.prefix[: shape.lo]):
            item = self._term(term, f"{path}[{i}]", level)
            if item is None:
                return None
            items.append(item)
        names = [f"item_{i}" for i in range(len(items))]
        node = _closed({name: item[0] for name, item in zip(names, items)})
        return node, lambda value: [item[1](value[name]) for name, item in zip(names, items)]

    def _object(self, shape: Obj, path: str, level: int) -> Coded | None:
        if not shape.props and shape.rest:
            return self._map(shape, path, level)
        if any(term != TRUE for _, term in shape.rest):
            note = f"{path}: properties that are not named in the schema cannot be returned"
            self._note(self.notes, note)
        props: dict[str, dict] = {}
        decoders: dict[str, Decode] = {}
        dropped = set()
        for name, term in shape.props:
            coded = self._term(term, f"{path}.{name}", level)
            if coded is None:
                if name in shape.required:
                    return None
                continue
            props[name], decoders[name] = coded
            missing = name not in shape.required and not self.optional
            if missing and not self.source.accepts(None, term):
                props[name] = _nullable(props[name])
                dropped.add(name)
        if shape.lo > len(props) or (shape.hi is not None and shape.hi < len(shape.required)):
            return None
        required = [name for name in props if name in shape.required or not self.optional]
        if shape.lo > len(shape.required) or (shape.hi is not None and shape.hi < len(props)):
            self._note(self.late, f"{path}: the number of properties")

        def decode(value: dict) -> dict:
            return {
                name: decoders[name](v)
                for name, v in value.items()
                if not (v is None and name in dropped)
            }

        plain = not dropped and all(d is _same for d in decoders.values())
        return _closed(props, required), _same if plain else decode

    def _map(self, shape: Obj, path: str, level: int) -> Coded | None:
        if len(shape.rest) > 1:
            raise UnsupportedError(f"{path}: a map whose values differ by the pattern of the key")
        ((names, term),) = shape.rest
        coded = self._term(term, f"{path}.*", level)
        if coded is None:
            return None if shape.lo else (_closed({}), _same)
        self._note(self.late, f"{path}: no key twice")
        pair = _closed({"key": self._text(names, f"{path} (names)"), "value": coded[0]})
        node: dict = {"type": "array", "items": pair, "description": "One entry per key."}
        node |= {"minItems": shape.lo} if shape.lo else {}
        node |= {"maxItems": shape.hi} if shape.hi is not None else {}

        def decode(value: list) -> dict:
            out = {entry["key"]: coded[1](entry["value"]) for entry in value}
            if len(out) < len(value):
                raise ViolationError(path, "a key occurs twice")
            return out

        return node, decode


def _about(node: dict) -> dict:
    return {k: node[k] for k in ("title", "description") if isinstance(node.get(k), str)}


def _describe(node: dict, about: dict) -> dict:
    if not about:
        return node
    if "$ref" in node:  # a reference has to stand alone
        return {"anyOf": [node], **about}
    texts = [about.get("description"), node.get("description")]
    merged = {**node, **about}
    if all(texts) and texts[0] != texts[1]:
        merged["description"] = "\n\n".join(map(str, texts))
    return merged


def _closed(props: dict[str, dict], required: Iterable[str] | None = None) -> dict:
    return {
        "type": "object",
        "properties": props,
        "required": list(props if required is None else required),
        "additionalProperties": False,
    }


def _nullable(node: dict) -> dict:
    about = _about(node)
    rest = {k: v for k, v in node.items() if k not in about}
    if rest.keys() == {"type"} and rest["type"] not in ("array", "object"):
        kinds = rest["type"] if isinstance(rest["type"], list) else [rest["type"]]
        rest = {"type": [*kinds, "null"]}
    elif rest.keys() == {"anyOf"}:
        rest = {"anyOf": [*rest["anyOf"], {"type": "null"}]}
    else:
        rest = {"anyOf": [rest, {"type": "null"}]}
    hint(about, null="leave this out")
    return {**rest, **about}


def _refs(node: Any) -> Iterable[str]:
    if isinstance(node, list):
        for child in node:
            yield from _refs(child)
    elif isinstance(node, dict):
        for key, child in node.items():
            if key == "$ref" and isinstance(child, str):
                yield child
            elif key not in ("enum", "const", "default", "examples", "$defs", "definitions"):
                yield from _refs(child)


def _key(value: Any) -> str:
    """Equal JSON values have equal keys, and 1 is not true."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return nums.to_text(nums.to_decimal(value))
    if isinstance(value, list):
        return f"[{','.join(map(_key, value))}]"
    if isinstance(value, dict):
        return f"{{{','.join(f'{json.dumps(k)}:{_key(value[k])}' for k in sorted(value))}}}"
    return json.dumps(value)
