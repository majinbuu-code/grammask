"""Normalises JSON Schema into shapes that a grammar can be read off from.

JSON Schema is a language of *constraints*: ``allOf``, ``$ref`` siblings, ``not``
and ``if`` all pile conditions onto the same value.  A grammar needs the opposite,
a list of *alternatives*.  This module converts one into the other.

A **term** is a set of schemas a value must satisfy together.  ``shapes(term)``
rewrites it as a list of ``Shape`` alternatives, each fixing one JSON type and
describing its children by further terms.  A document has finitely many
subschemas and therefore finitely many sets of them, so recursive schemas
terminate even when ``allOf`` keeps intersecting them with each other.  (Negating
sets can go on for ever in contrived schemas; ``MAX_TERMS`` catches those.)
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, replace
from decimal import Decimal
from functools import reduce
from typing import Any
from urllib.parse import unquote

from . import numbers as nums
from . import regex as rx
from .errors import SchemaError, UnsupportedError
from .formats import format_regex
from .pattern import search
from .regex import ANYTHING, EMPTY, Regex

Term = frozenset[int]  # indices into Schema.atoms; empty means "anything goes"
TRUE: Term = frozenset()

MAX_SHAPES = 2_000
MAX_TERMS = 5_000


@dataclass(frozen=True)
class Null:
    pass


@dataclass(frozen=True)
class Bool:
    value: bool


@dataclass(frozen=True)
class Num:
    regex: Regex  # over decimal numerals


@dataclass(frozen=True)
class Str:
    regex: Regex  # over the decoded characters, not their JSON escapes


@dataclass(frozen=True)
class Arr:
    prefix: tuple[Term, ...] = ()
    rest: Term = TRUE
    lo: int = 0
    hi: int | None = None

    def item(self, i: int) -> Term:
        return self.prefix[i] if i < len(self.prefix) else self.rest


@dataclass(frozen=True)
class Obj:
    props: tuple[tuple[str, Term], ...] = ()  # named properties, in schema order
    required: frozenset[str] = frozenset()  # always a subset of the names above
    # Every other name: disjoint name languages, each with a term for the value.
    # A name in none of them is forbidden.
    rest: tuple[tuple[Regex, Term], ...] = ((ANYTHING, TRUE),)
    lo: int = 0
    hi: int | None = None

    def unnamed(self) -> tuple[tuple[Regex, Term], ...]:
        """``rest`` with the named properties taken out."""
        named = rx.negate(rx.alt(*(rx.literal(name) for name, _ in self.props)))
        pairs = ((rx.both(names, named), term) for names, term in self.rest)
        return tuple((names, term) for names, term in pairs if not rx.is_empty(names))

    def value(self, name: str) -> Term | None:
        """The term for a property's value, or None if the name is not allowed."""
        for known, term in self.props:
            if known == name:
                return term
        return next((t for names, t in self.rest if rx.matches(names, name)), None)


Shape = Null | Bool | Num | Str | Arr | Obj

ANY_SHAPES: tuple[Shape, ...] = (
    Null(), Bool(True), Bool(False), Num(nums.JSON_NUMBER), Str(ANYTHING), Arr(), Obj(),
)  # fmt: skip

_TYPES = {
    "null": lambda s: isinstance(s, Null),
    "boolean": lambda s: isinstance(s, Bool),
    "number": lambda s: isinstance(s, Num),
    "string": lambda s: isinstance(s, Str),
    "array": lambda s: isinstance(s, Arr),
    "object": lambda s: isinstance(s, Obj),
}

# Keywords that describe a schema without constraining any value.
_ANNOTATIONS = frozenset((
    "title", "description", "default", "examples", "deprecated", "readOnly", "writeOnly",
    "$comment", "$schema", "$id", "$anchor", "$dynamicAnchor", "$defs", "definitions",
))  # fmt: skip

# Keywords that constrain a value in ways no finite grammar here can track, or
# that need reference scopes this engine does not implement.
_REFUSED = (
    "contains", "minContains", "maxContains", "unevaluatedItems", "unevaluatedProperties",
    "$dynamicRef", "$recursiveRef",
)  # fmt: skip


class _InProgress(Exception):
    """A term was needed while it was still being computed."""


class Schema:
    def __init__(self, document: Any):
        self.document = document
        self.atoms: list[tuple[str, Any]] = []
        self._index: dict[tuple[str, str], int] = {}
        self._shapes: dict[Term, tuple[Shape, ...] | None] = {}
        self._anchors: dict[str, Any] = {}
        self._rebased = False  # does any subschema change what "#" means?
        self._find_anchors(document, root=True)
        dialect = document.get("$schema") if isinstance(document, dict) else None
        if isinstance(dialect, str) and "//json-schema.org/" not in dialect:
            raise UnsupportedError(f"custom meta-schema {dialect!r}")
        self.root = self.term(document)
        self.satisfiable = self._solve()

    # ------------------------------------------------------------------ terms

    def term(self, schema: Any) -> Term:
        if schema is True or (isinstance(schema, dict) and _ANNOTATIONS.issuperset(schema)):
            return TRUE
        return self._atom("schema", schema)

    def _not(self, term: Term) -> Term:
        if len(term) == 1:
            kind, body = self.atoms[next(iter(term))]
            if kind == "not":  # without this, recursive negations would never repeat
                return body
        return self._atom("not", term)

    def _atom(self, kind: str, body: Any) -> Term:
        # Equal subschemas share an atom, wherever in the document they are.  Key
        # order is part of the identity because it decides property order.
        key = (kind, json.dumps(sorted(body) if kind == "not" else body, default=repr))
        if key not in self._index:
            if len(self.atoms) >= MAX_TERMS:
                raise UnsupportedError(f"schema expands to more than {MAX_TERMS} subschemas")
            self._index[key] = len(self.atoms)
            self.atoms.append((kind, body))
        return frozenset([self._index[key]])

    # ------------------------------------------------------------- references

    def _find_anchors(self, node: Any, root: bool = False) -> None:
        if isinstance(node, list):
            for child in node:
                self._find_anchors(child)
        elif isinstance(node, dict):
            for keyword in ("$anchor", "$dynamicAnchor"):
                if isinstance(node.get(keyword), str):
                    self._anchors[node[keyword]] = node
            if isinstance(node.get("$id"), str) and not root:
                self._rebased = True
            for key, child in node.items():
                if key not in ("const", "enum", "default", "examples"):
                    self._find_anchors(child)

    def _resolve(self, ref: Any) -> Any:
        if not isinstance(ref, str):
            raise SchemaError(f"$ref must be a string, got {ref!r}")
        if self._rebased:
            raise UnsupportedError("$ref in a document with nested $id")
        base, _, fragment = ref.partition("#")
        if base and not (isinstance(self.document, dict) and self.document.get("$id") == base):
            raise UnsupportedError(f"$ref to another document: {ref!r}")
        if fragment and not fragment.startswith("/"):
            if fragment not in self._anchors:
                raise SchemaError(f"$ref to an unknown anchor: {ref!r}")
            return self._anchors[fragment]
        node = self.document
        for part in unquote(fragment).split("/")[1:]:
            part = part.replace("~1", "/").replace("~0", "~")
            try:
                node = node[int(part)] if isinstance(node, list) else node[part]
            except (KeyError, IndexError, TypeError, ValueError):
                raise SchemaError(f"$ref points nowhere: {ref!r}") from None
        return node

    # ----------------------------------------------------------------- shapes

    def shapes(self, term: Term) -> tuple[Shape, ...]:
        """The alternatives a value may take to satisfy every schema in ``term``."""
        if term in self._shapes:
            known = self._shapes[term]
            if known is None:
                raise _InProgress
            return known
        if any(kind == "not" and body <= term for kind, body in map(self.atoms.__getitem__, term)):
            self._shapes[term] = ()  # "A and not A"
            return ()
        self._shapes[term] = None
        try:
            groups = (self._atom_shapes(i) for i in sorted(term))
            result = reduce(self._conjoin, groups, ANY_SHAPES)
        except BaseException:
            del self._shapes[term]
            raise
        self._shapes[term] = result
        return result

    def _conjoin(self, xs: Iterable[Shape], ys: Iterable[Shape]) -> tuple[Shape, ...]:
        ys = tuple(ys)
        out = dict.fromkeys(s for x in xs for y in ys if (s := self._meet(x, y)) is not None)
        if len(out) > MAX_SHAPES:
            raise UnsupportedError(f"schema expands to more than {MAX_SHAPES} alternatives")
        return tuple(out)

    def _meet(self, a: Shape, b: Shape) -> Shape | None:
        """The values that fit both shapes, or None if there are none."""
        if a == b:
            return a
        if isinstance(a, Num) and isinstance(b, Num):
            return _unless_empty(Num, rx.both(a.regex, b.regex))
        if isinstance(a, Str) and isinstance(b, Str):
            return _unless_empty(Str, rx.both(a.regex, b.regex))
        if isinstance(a, Arr) and isinstance(b, Arr):
            size = max(len(a.prefix), len(b.prefix))
            prefix = tuple(a.item(i) | b.item(i) for i in range(size))
            lo, hi = max(a.lo, b.lo), _least(a.hi, b.hi)
            return Arr(prefix, a.rest | b.rest, lo, hi) if hi is None or lo <= hi else None
        if isinstance(a, Obj) and isinstance(b, Obj):
            return self._meet_objects(a, b)
        return None

    def _meet_objects(self, a: Obj, b: Obj) -> Obj | None:
        lo, hi = max(a.lo, b.lo), _least(a.hi, b.hi)
        if hi is not None and lo > hi:
            return None
        props = []
        for name in dict.fromkeys(name for name, _ in a.props + b.props):
            left, right = a.value(name), b.value(name)
            if left is None or right is None:
                props.append((name, self.term(False)))
            else:
                props.append((name, left | right))
        rest = tuple(
            (names, s | t)
            for p, s in a.rest
            for q, t in b.rest
            if not rx.is_empty(names := rx.both(p, q))
        )
        return Obj(tuple(props), a.required | b.required, rest, lo, hi)

    def _atom_shapes(self, index: int) -> tuple[Shape, ...]:
        kind, body = self.atoms[index]
        if kind == "not":
            return self._negate(self.shapes(body))
        if body is False:
            return ()
        if not isinstance(body, dict):
            raise SchemaError(f"a schema must be an object or a boolean, got {body!r}")
        for keyword in _REFUSED:
            if keyword in body:
                raise UnsupportedError(f"keyword {keyword!r}")
        if body.get("uniqueItems"):
            raise UnsupportedError("keyword 'uniqueItems'")

        groups = [self._own_shapes(body)]
        if "$ref" in body:
            groups.append(self.shapes(self.term(self._resolve(body["$ref"]))))
        if "const" in body:
            groups.append(self._constant(body["const"]))
        if "enum" in body:
            groups.append(tuple(s for v in body["enum"] for s in self._constant(v)))
        groups += (self.shapes(self.term(s)) for s in body.get("allOf", ()))
        if "anyOf" in body:
            groups.append(tuple(s for x in body["anyOf"] for s in self.shapes(self.term(x))))
        if "oneOf" in body:
            groups.append(self._exactly_one([self.term(s) for s in body["oneOf"]]))
        if "not" in body:
            groups.append(self.shapes(self._not(self.term(body["not"]))))
        if "if" in body and ("then" in body or "else" in body):
            test = self.term(body["if"])
            then = self.shapes(test | self.term(body.get("then", True)))
            other = self.shapes(self._not(test) | self.term(body.get("else", True)))
            groups.append(then + other)
        groups += self._dependencies(body)
        return reduce(self._conjoin, groups)

    def _own_shapes(self, body: dict) -> tuple[Shape, ...]:
        """The keywords that describe one value directly, without combining schemas."""
        types = body.get("type", list(_TYPES))
        types = [types] if isinstance(types, str) else list(types)
        out: list[Shape] = []
        for name in types:
            if name == "integer":
                if "number" not in types:
                    out.append(Num(nums.WHOLE))
            elif name in _TYPES:
                out += filter(_TYPES[name], ANY_SHAPES)
            else:
                raise SchemaError(f"unknown type {name!r}")
        made = (self._constrain(shape, body) for shape in out)
        return tuple(shape for shape in made if shape is not None)

    def _constrain(self, shape: Shape, body: dict) -> Shape | None:
        if isinstance(shape, Num):
            return self._number(shape, body)
        if isinstance(shape, Str):
            return self._string(shape, body)
        if isinstance(shape, Arr):
            return self._array(body)
        if isinstance(shape, Obj):
            return self._object(body)
        return shape

    def _number(self, shape: Num, body: dict) -> Shape | None:
        parts = [shape.regex]
        for keyword, build, strict in (
            ("minimum", nums.at_least, False),
            ("maximum", nums.at_most, False),
            ("exclusiveMinimum", nums.at_least, True),
            ("exclusiveMaximum", nums.at_most, True),
        ):
            if keyword in body:
                parts.append(build(_decimal(body, keyword), strict=strict))
        if "multipleOf" in body:
            parts.append(nums.multiple_of(_decimal(body, "multipleOf")))
        return _unless_empty(Num, rx.both(*parts))

    def _string(self, shape: Str, body: dict) -> Shape | None:
        parts = [shape.regex]
        lo, hi = _bounds(body, "minLength", "maxLength")
        if lo or hi is not None:
            parts.append(rx.repeat(rx.ANY_CHAR, lo, hi) if hi is None or lo <= hi else EMPTY)
        if "pattern" in body:
            parts.append(search(body["pattern"]))
        if "format" in body:
            parts.append(format_regex(body["format"]))
        return _unless_empty(Str, rx.both(*parts))

    def _array(self, body: dict) -> Arr | None:
        items = body.get("items", True)
        prefix = body.get("prefixItems", ())
        if isinstance(items, list):  # tuples before draft 2020-12
            prefix, items = items, body.get("additionalItems", True)
        lo, hi = _bounds(body, "minItems", "maxItems")
        if items is False:
            hi = _least(hi, len(prefix))
        if hi is not None and lo > hi:
            return None
        return Arr(tuple(self.term(s) for s in prefix), self.term(items), lo, hi)

    def _object(self, body: dict) -> Obj | None:
        patterns = [(search(p), self.term(s)) for p, s in body.get("patternProperties", {}).items()]
        # Split the names by which patterns they match.  A name matching several
        # must satisfy all of their schemas; one matching none is "additional".
        classes: list[tuple[Regex, Term, bool]] = [(ANYTHING, TRUE, False)]
        for regex, term in patterns:
            classes = [
                (names, value, hit)
                for old, value, was_hit in classes
                for names, value, hit in (
                    (rx.both(old, regex), value | term, True),
                    (rx.both(old, rx.negate(regex)), value, was_hit),
                )
                if not rx.is_empty(names)
            ]
        extra = body.get("additionalProperties", True)
        rest = [
            (n, t if hit else self.term(extra))
            for n, t, hit in classes
            if hit or extra is not False
        ]
        if "propertyNames" in body:
            allowed = [
                s.regex for s in self.shapes(self.term(body["propertyNames"])) if isinstance(s, Str)
            ]
            names_ok = rx.alt(*allowed)
            rest = [(b, t) for n, t in rest if not rx.is_empty(b := rx.both(n, names_ok))]
        else:
            names_ok = ANYTHING

        props: dict[str, Term] = {}
        for name, sub in body.get("properties", {}).items():
            matched = (t for regex, t in patterns if rx.matches(regex, name))
            ok = rx.matches(names_ok, name)
            props[name] = frozenset().union(self.term(sub), *matched) if ok else self.term(False)
        required = body.get("required", ())
        others = Obj((), frozenset(), tuple(rest))
        for name in required:
            if name not in props:
                value = others.value(name)
                props[name] = self.term(False) if value is None else value
        lo, hi = _bounds(body, "minProperties", "maxProperties")
        if hi is not None and lo > hi:
            return None
        return Obj(tuple(props.items()), frozenset(required), tuple(rest), lo, hi)

    def _constant(self, value: Any) -> tuple[Shape, ...]:
        if value is None:
            return (Null(),)
        if isinstance(value, bool):
            return (Bool(value),)
        if isinstance(value, (int, float, Decimal)):
            return (Num(nums.equal_to(nums.to_decimal(value))),)
        if isinstance(value, str):
            return (Str(rx.literal(value)),)
        if isinstance(value, list):
            items = tuple(self.term({"const": v}) for v in value)
            return (Arr(items, self.term(False), len(items), len(items)),)
        props = tuple((k, self.term({"const": v})) for k, v in value.items())
        return (Obj(props, frozenset(value), (), len(props), None),)

    def _dependencies(self, body: dict) -> Iterable[tuple[Shape, ...]]:
        rules = {**body.get("dependencies", {}), **body.get("dependentSchemas", {})}
        rules.update({k: {"required": v} for k, v in rules.items() if isinstance(v, list)})
        needs = [*rules.items()]
        needs += ((k, {"required": v}) for k, v in body.get("dependentRequired", {}).items())
        for name, then in needs:
            absent = self.shapes(self.term({"properties": {name: False}}))
            present = self.shapes(self.term({"required": [name]}) | self.term(then))
            yield absent + present

    def _exactly_one(self, terms: list[Term]) -> tuple[Shape, ...]:
        out: list[Shape] = []
        for i, term in enumerate(terms):
            clashes = [
                other
                for j, other in enumerate(terms)
                if i != j and not self._surely_empty(term | other)
            ]
            for other in clashes:
                term |= self._not(other)
            out += self.shapes(term)
        return tuple(out)

    def _surely_empty(self, term: Term, above: frozenset[Term] = frozenset()) -> bool:
        """A quick one-sided check; False may also mean "cannot tell yet"."""
        if term in above:
            return False
        above |= {term}
        try:
            shapes = self.shapes(term)
        except _InProgress:
            return False
        for shape in shapes:
            if isinstance(shape, Arr):
                needed = [shape.item(i) for i in range(min(shape.lo, len(shape.prefix) + 1))]
            elif isinstance(shape, Obj):
                needed = [t for name, t in shape.props if name in shape.required]
            else:
                needed = []
            if not any(self._surely_empty(t, above) for t in needed):
                return False
        return True

    def accepts(self, value: Any, term: Term | None = None) -> bool:
        """Is this parsed JSON value valid?"""
        return any(self._holds(s, value) for s in self.shapes(self.root if term is None else term))

    def _holds(self, shape: Shape, value: Any) -> bool:
        if isinstance(shape, Null):
            return value is None
        if isinstance(shape, Bool):
            return value is shape.value
        if isinstance(shape, Num):
            if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
                return False
            if shape.regex is nums.JSON_NUMBER:
                return True
            return rx.matches(shape.regex, nums.to_text(nums.to_decimal(value)))
        if isinstance(shape, Str):
            return isinstance(value, str) and rx.matches(shape.regex, value)
        if not isinstance(value, (list, dict)):
            return False
        if len(value) < shape.lo or (shape.hi is not None and len(value) > shape.hi):
            return False
        if isinstance(shape, Arr):
            return isinstance(value, list) and all(
                self.accepts(v, shape.item(i)) for i, v in enumerate(value)
            )
        if not isinstance(value, dict):
            return False
        terms = ((shape.value(name), v) for name, v in value.items())
        return shape.required <= value.keys() and all(
            term is not None and self.accepts(v, term) for term, v in terms
        )

    # --------------------------------------------------------------- negation

    def _negate(self, shapes: tuple[Shape, ...]) -> tuple[Shape, ...]:
        return reduce(self._conjoin, (self._negate_one(s) for s in shapes), ANY_SHAPES)

    def _negate_one(self, shape: Shape) -> tuple[Shape, ...]:
        """Everything that does *not* fit one shape."""
        others = [s for s in ANY_SHAPES if type(s) is not type(shape)]
        if isinstance(shape, Bool):
            return (*others, Bool(not shape.value))
        if isinstance(shape, Num):
            # "Any number" is spelled with exponents, which other terms never use.
            rest = EMPTY if shape.regex is nums.JSON_NUMBER else rx.negate(shape.regex)
            regex = rx.both(nums.DECIMAL, rest)
            return (*others, *(() if rx.is_empty(regex) else (Num(regex),)))
        if isinstance(shape, Str):
            regex = rx.negate(shape.regex)
            return (*others, *(() if rx.is_empty(regex) else (Str(regex),)))
        if isinstance(shape, (Arr, Obj)):
            # De Morgan: break one of the conditions, leave the others open.
            if shape.lo:
                others.append(replace(type(shape)(), hi=shape.lo - 1))
            if shape.hi is not None:
                others.append(replace(type(shape)(), lo=shape.hi + 1))
        if isinstance(shape, Arr):
            for i, term in enumerate(shape.prefix):
                if term:
                    head = (TRUE,) * i + (self._not(term),)
                    others.append(Arr(head, TRUE, lo=i + 1))
            reachable = shape.hi is None or shape.hi > len(shape.prefix)
            if shape.rest and reachable:
                raise UnsupportedError("'not' of a schema that constrains every array item")
        if isinstance(shape, Obj):
            for name, term in shape.props:
                if name in shape.required:
                    others.append(Obj(props=((name, self.term(False)),)))
                if term:
                    broken = ((name, self._not(term)),)
                    others.append(Obj(props=broken, required=frozenset([name])))
            if shape.rest != Obj().rest:
                raise UnsupportedError("'not' of a schema that constrains unnamed properties")
        return tuple(others)

    # ---------------------------------------------------------- satisfiability

    def _solve(self) -> frozenset[Term]:
        """All reachable terms that at least one finite value satisfies.

        ``{"properties": {"next": {"$ref": "#"}}, "required": ["next"]}`` looks
        fine locally but only an infinite document fits it.  The least fixpoint
        finds such terms: start by assuming nothing is satisfiable and keep adding
        terms whose requirements are met.  Compiling the whole closure here also
        means every unsupported keyword is reported now, not halfway through a
        generation.
        """
        reachable: dict[Term, tuple[Shape, ...]] = {}
        todo = [self.root]
        while todo:
            term = todo.pop()
            if term in reachable:
                continue
            if len(reachable) >= MAX_TERMS:
                raise UnsupportedError(f"schema expands to more than {MAX_TERMS} subschemas")
            try:
                reachable[term] = self.shapes(term)
            except _InProgress:
                raise SchemaError("a $ref leads back to itself without consuming input") from None
            for shape in reachable[term]:
                if isinstance(shape, Arr):
                    todo += (*shape.prefix, shape.rest)
                elif isinstance(shape, Obj):
                    todo += (t for _, t in shape.props)
                    todo += (t for _, t in shape.rest)
        good: set[Term] = set()
        while True:
            new = {
                term
                for term, shapes in reachable.items()
                if term not in good and any(self.fits(s, good) for s in shapes)
            }
            if not new:
                break
            good |= new
        for shapes in reachable.values():
            for shape in shapes:
                if not isinstance(shape, Obj) or shape.lo <= len(shape.required) + 1:
                    continue
                if any(t in good for _, t in shape.unnamed()):
                    # Counting unnamed properties means remembering all of their
                    # names, since a repeated name does not count twice.
                    raise UnsupportedError("minProperties beyond the required properties")
        return frozenset(good)

    @staticmethod
    def fits(shape: Shape, good: Iterable[Term]) -> bool:
        """Can ``shape`` be completed using only children in ``good``?"""
        if isinstance(shape, Arr):
            needed = range(min(shape.lo, len(shape.prefix) + 1))
            return all(shape.item(i) in good for i in needed)
        if isinstance(shape, Obj):
            usable = [name for name, t in shape.props if t in good]
            if not shape.required.issubset(usable):
                return False
            if shape.hi is not None and len(shape.required) > shape.hi:
                return False
            spare = any(t in good for _, t in shape.unnamed())
            return len(usable) + spare >= shape.lo
        return True


def _unless_empty(kind: type[Num] | type[Str], regex: Regex) -> Num | Str | None:
    return None if rx.is_empty(regex) else kind(regex)


def _least(a: int | None, b: int | None) -> int | None:
    return b if a is None else a if b is None else min(a, b)


def _bounds(body: dict, low: str, high: str) -> tuple[int, int | None]:
    values = []
    for keyword in (low, high):
        value = body.get(keyword)
        if value is not None and (isinstance(value, bool) or value != int(value) or value < 0):
            raise SchemaError(f"{keyword} must be a non-negative integer, got {value!r}")
        values.append(None if value is None else int(value))
    return values[0] or 0, values[1]


def _decimal(body: dict, keyword: str):
    value = body[keyword]
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise SchemaError(f"{keyword} must be a number, got {value!r}")
    return nums.to_decimal(value)
