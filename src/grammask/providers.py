"""What OpenAI and Anthropic enforce, and what is lost on the way.

Both APIs constrain decoding on their side, so there are no logits to mask.  But
neither takes just any schema, and what they do not take they reject, or accept
and ignore.  ``fit(schema, provider)`` works out

* ``Fit.schema``: what to send, the strongest version the provider accepts;
* ``Fit.target``: what a reply has to look like, with nothing left out;
* ``Fit.losses``: every constraint that is in the second but not the first, each
  with a value that would slip through.

The rewriting is not taken on trust.  ``Fit.counterexample()`` compares the two
schemas with ``compare.py``, which knows nothing about how they came about.

The rules are those of the public documentation, read on 2026-12-31, for current
models.  Claude 5.5 and earlier may also change the capitalization of enum values,
which a reader reports as a violation.
https://developers.openai.com/api/docs/guides/structured-outputs
https://platform.claude.com/docs/en/build-with-claude/structured-outputs/schema-rules
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from .compare import counterexample
from .encode import MAX_WORDS, Encoder, hint
from .errors import UnsupportedError, ViolationError
from .grammar import Grammar
from .numbers import simplify
from .reader import Reader
from .regex import words
from .schema import Num, Schema

_LIMITS = ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf")
_FORMATS = {
    "date-time", "time", "date", "duration", "email", "hostname", "ipv4", "ipv6", "uuid",
}  # fmt: skip


@dataclass(frozen=True)
class Provider:
    name: str
    formats: frozenset[str]
    optional: bool  # may properties be missing from "required"?
    recursion: bool
    ranges: bool  # are limits on numbers, text length and list length enforced?


OPENAI = Provider("openai", frozenset(_FORMATS), optional=False, recursion=True, ranges=True)
ANTHROPIC = Provider(
    "anthropic", frozenset(_FORMATS | {"uri"}), optional=True, recursion=False, ranges=False
)
PROVIDERS = {p.name: p for p in (OPENAI, ANTHROPIC)}

# "Complex {n,m} quantifiers with large ranges" are refused, without saying what is
# large.  This is a guess on the careful side.
_MAX_REPEAT = 100
# Look-around, word boundaries, back references, \p{...} and \u{...}.
# An escape, a character class or the start of a group that captures nothing.
_GROUP = re.compile(r"\\.|\[(?:\\.|[^\]\\])*\]|\(\?:")
_NOT_PORTABLE = re.compile(r"\(\?(?!:)|\\[bB1-9pPku]")


@dataclass(frozen=True)
class Loss:
    """A constraint the provider does not enforce."""

    path: str
    rules: dict[str, Any]
    example: str  # JSON text the provider lets through

    def __str__(self) -> str:
        rules = ", ".join(f"{k} {json.dumps(v, ensure_ascii=False)}" for k, v in self.rules.items())
        return f"{self.path}: {rules} is not enforced, so {self.example} can come back"


def fit(schema: Any, provider: str, *, depth: int = 3) -> Fit:
    """Prepare a schema for "openai" or "anthropic".

    ``schema`` is a dict, JSON text or a Pydantic model.  ``depth`` is how many
    levels of a recursive schema to write out where recursion is not accepted.
    Raises ``UnsupportedError`` if there is no faithful way to express the schema.
    """
    if provider not in PROVIDERS:
        raise ValueError(f"provider must be one of {', '.join(map(repr, PROVIDERS))}")
    if hasattr(schema, "model_json_schema"):
        schema = schema.model_json_schema()
    elif isinstance(schema, (str, bytes)):
        schema = json.loads(schema)
    return Fit(schema, PROVIDERS[provider], depth)


class Fit:
    """A schema prepared for one provider.  Build it with ``fit()``."""

    def __init__(self, document: Any, provider: Provider, depth: int):
        self.provider = provider
        self._encoder = Encoder(
            document, optional=provider.optional, recursion=provider.recursion, depth=depth
        )
        self.target: dict = self._encoder.schema
        self.losses: list[Loss] = []
        self.schema: dict = self._relax(self.target, "$")
        if provider is OPENAI:
            _check_size(self.schema)

    @property
    def notes(self) -> list[str]:
        """Valid values that cannot come back, and keywords that were ignored."""
        return list(self._encoder.notes)

    @property
    def late(self) -> list[str]:
        """Constraints that are only checked once the reply is complete."""
        return list(self._encoder.late)

    @property
    def exact(self) -> bool:
        """Is every reply the provider lets through known to be valid?"""
        return not self.late and self.counterexample() is None

    def counterexample(self) -> str | None:
        """A reply the provider accepts and the schema does not; None proves there is none."""
        return self._gap

    @cached_property
    def _gap(self) -> str | None:
        return counterexample(self.schema, self.target)

    # --------------------------------------------------------------- requests

    def request(self, name: str = "reply") -> dict[str, Any]:
        """Arguments for ``responses.create`` (OpenAI) or ``messages.create`` (Anthropic)."""
        if self.provider is OPENAI:
            form = {"type": "json_schema", "name": name, "strict": True, "schema": self.schema}
            return {"text": {"format": form}}
        return {"output_config": {"format": {"type": "json_schema", "schema": self.schema}}}

    def tool(self, name: str, description: str) -> dict[str, Any]:
        """A strict tool whose arguments are this schema."""
        tool = {"name": name, "description": description, "strict": True}
        if self.provider is OPENAI:
            return {"type": "function", **tool, "parameters": self.schema}
        return {**tool, "input_schema": self.schema}

    # ---------------------------------------------------------------- replies

    def reader(self) -> Reader:
        """Checks one reply while it streams in."""
        return Reader(self._grammar, self._accept)

    def read(self, reply: Any) -> Any:
        """The value of a complete reply: JSON text, or parsed tool arguments."""
        reader = self.reader()
        reader.feed(reply if isinstance(reply, str) else json.dumps(reply))
        return reader.finish()

    def ask(self, client: Any, *, attempts: int = 2, **request: Any) -> Any:
        """Send a request with the provider's own SDK client; see ``clients.ask``."""
        from .clients import ask

        return ask(self, client, attempts=attempts, **request)

    @cached_property
    def _grammar(self) -> Grammar:
        return Grammar.from_schema(self.target, whitespace=0, property_order="any")

    def _accept(self, reply: Any) -> Any:
        value = self._encoder.decode(reply)
        if not self._encoder.source.accepts(value):
            raise ViolationError("$", f"breaks one of these rules: {'; '.join(self.late)}")
        return value

    # --------------------------------------------------------------- relaxing

    def _relax(self, node: dict, path: str) -> dict:
        """The closest schema the provider accepts.  Notes down what gives way."""
        out = dict(node)
        if "$defs" in node:
            out["$defs"] = {k: self._relax(v, f"<{k}>") for k, v in node["$defs"].items()}
        if "anyOf" in node:
            out["anyOf"] = [self._relax(option, path) for option in node["anyOf"]]
        elif node.get("type") == "object":
            wrapped = path == "$" and self._encoder.wrapped
            out["properties"] = {
                name: self._relax(sub, path if wrapped else f"{path}.{name}")
                for name, sub in node["properties"].items()
            }
        elif node.get("type") == "array":
            out["items"] = self._relax(node["items"], f"{path}[]")
            if not self.provider.ranges:
                self._relax_array(node, out, path)
        elif node.get("type") == "string":
            self._relax_text(node, out, path)
        elif node.get("type") in ("integer", "number") and not self.provider.ranges:
            self._relax_number(node, out, path)
        return out

    def _drop(self, node: dict, out: dict, path: str, *rules: str) -> None:
        """Leave rules out, unless they never mattered; tell the model about them."""
        dropped = {rule: out.pop(rule) for rule in rules if rule in out}
        if not dropped:
            return
        if node["type"] == "array":  # the items are not the point here
            blank = {"items": {"type": "null"}}
            example = counterexample({**out, **blank}, {**node, **blank})
        else:
            example = counterexample(out, node)
        if example is not None:
            hint(out, **dropped)
            self.losses.append(Loss(path, dropped, example))

    def _relax_number(self, node: dict, out: dict, path: str) -> None:
        if not any(rule in node for rule in _LIMITS):
            return
        schema = Schema({k: v for k, v in node.items() if k in ("type", *_LIMITS)})
        shapes = [s for s in schema.shapes(schema.root) if isinstance(s, Num)]
        values = words(simplify(shapes[0].regex), MAX_WORDS) if shapes else None
        if values and node["type"] == "integer":  # a short range can be listed
            for rule in _LIMITS:
                out.pop(rule, None)
            out["enum"] = sorted(map(int, values))
        else:
            self._drop(node, out, path, *_LIMITS)

    def _relax_text(self, node: dict, out: dict, path: str) -> None:
        if node.get("format") not in self.provider.formats:
            self._drop(node, out, path, "format")
        pattern = node.get("pattern")
        if pattern is not None and not self._portable(pattern):
            self._drop(node, out, path, "pattern")
        if self.provider.ranges:
            return
        if "pattern" in out:  # only plain groups are documented, and nothing refers to them
            out["pattern"] = _GROUP.sub(lambda m: "(" if m[0] == "(?:" else m[0], out["pattern"])
        lo, hi = node.get("minLength", 0), node.get("maxLength")
        # Lengths are accepted but not enforced, patterns are.  "." and "\s" together
        # are every character, spelled with documented features only.
        limited = lo > 0 or hi is not None
        if limited and not {"pattern", "format"} & out.keys() and max(lo, hi or 0) <= _MAX_REPEAT:
            out.pop("minLength", None)
            out.pop("maxLength", None)
            at_least = r"(.|\s)" if lo == 1 else rf"(.|\s){{{lo}}}"
            out["pattern"] = at_least if hi is None else rf"^(.|\s){{{lo},{hi}}}$"
        self._drop(node, out, path, "minLength", "maxLength")

    def _portable(self, pattern: str) -> bool:
        if _NOT_PORTABLE.search(pattern.replace("\\\\", "")):
            return False
        counts = re.findall(r"\{(\d+)(?:,(\d*))?\}", pattern)
        return self.provider.ranges or all(int(n or 0) <= _MAX_REPEAT for c in counts for n in c)

    def _relax_array(self, node: dict, out: dict, path: str) -> None:
        if node.get("minItems", 0) > 1:  # 0 and 1 are the only values allowed
            self._drop(node, out, path, "minItems", "maxItems")
            out["minItems"] = 1
        else:
            self._drop(node, out, path, "maxItems")


def _nodes(node: dict, depth: int = 0) -> Iterator[tuple[dict, int]]:
    """Every subschema with the number of objects around it."""
    yield node, depth
    inside = depth + (node.get("type") == "object")
    for key in ("properties", "$defs"):
        for child in node.get(key, {}).values():
            yield from _nodes(child, inside if key == "properties" else 0)
    for child in (*node.get("anyOf", ()), *([node["items"]] if "items" in node else ())):
        yield from _nodes(child, inside)


def _check_size(schema: dict) -> None:
    """The documented size limits of OpenAI's structured outputs."""
    nodes = list(_nodes(schema))
    enums = [node["enum"] for node, _ in nodes if "enum" in node]
    names = [name for node, _ in nodes for k in ("properties", "$defs") for name in node.get(k, ())]
    text = [value for enum in enums for value in enum if isinstance(value, str)]
    for problem, broken in (
        ("more than 10 levels of nesting", max(depth for _, depth in nodes) > 10),
        ("more than 5000 properties", len(names) > 5_000),
        ("more than 1000 enum values", sum(map(len, enums)) > 1_000),
        ("more than 120000 characters of names", sum(map(len, names + text)) > 120_000),
        (
            "an enum of more than 250 values with more than 15000 characters",
            any(
                len(e) > 250 and sum(len(v) for v in e if isinstance(v, str)) > 15_000
                for e in enums
            ),
        ),
    ):
        if broken:
            raise UnsupportedError(f"OpenAI does not accept a schema with {problem}")
