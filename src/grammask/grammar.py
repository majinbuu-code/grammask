"""Byte-level grammars, driven by the same derivatives as the regex layer.

A grammar state is an expression: what the rest of the output may be.  Reading a
byte replaces it with its derivative.  Nested JSON needs a stack, and it is
already there: after ``[{`` the state is ``(rest of object) · (rest of array)``,
a concatenation whose right spine *is* the stack.  Rules are expanded only when
a byte reaches them, so recursive schemas are fine.

States are immutable and interned.  Forking a generation for beam search, or
rolling one back after a rejected speculative token, means keeping a reference.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from decimal import Decimal
from functools import cache
from typing import Any

from . import charset as cs
from . import numbers as nums
from . import pattern
from . import regex as rx
from .charset import CharSet
from .errors import SchemaError
from .regex import Regex
from .schema import Arr, Bool, Null, Num, Obj, Schema, Shape, Str, Term


class Node:
    """A grammar state.  Compare with ``is``: equal states are the same object."""

    __slots__ = ("op", "args", "serial", "_next", "_first")

    def __init__(self, op: str, args: tuple, serial: int):
        self.op = op
        self.args = args
        self.serial = serial  # creation order, so that results are reproducible
        self._next: dict[int, Node] = {}
        self._first: bytes | None = None

    def __repr__(self) -> str:
        if self.op == "text":
            regex, quoted, pending = self.args
            return f"{'str' if quoted else 'raw'}({rx.show(regex)}{pending or ''})"
        inner = (repr(a) for a in self.args)
        return (
            {"cat": " · ", "alt": " | "}.get(self.op, ", ")
            .join(inner)
            .join(("(", ")") if self.op in ("cat", "alt") else (f"{self.op}(", ")"))
        )


# ------------------------------------------------------- characters to bytes

_SHORT_ESCAPES = {'"': '"', "\\": "\\", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
_CONTROL = ((0x00, 0x1F),)
_MUST_ESCAPE = cs.union(_CONTROL, cs.of('"\\'))
_ESCAPES: dict[bytes, int] = {
    json.dumps(chr(cp), ensure_ascii=False)[1:-1].encode(): cp
    for lo, hi in _MUST_ESCAPE
    for cp in range(lo, hi + 1)
}


@cache
def decode(pending: bytes, quoted: bool) -> tuple[CharSet, bool]:
    """What characters could an incomplete encoding turn into?

    Returns them with a flag saying whether ``pending`` is already complete.
    Every character has exactly one spelling, the one ``json.dumps(...,
    ensure_ascii=False)`` uses.
    """
    if quoted and pending[:1] == b"\\":
        fits = [cp for esc, cp in _ESCAPES.items() if esc.startswith(pending)]
        return cs.from_ranges((cp, cp) for cp in fits), pending in _ESCAPES
    lead = pending[0]
    if lead < 0x80:
        raw = ((lead, lead),)
        return (() if quoted and cs.overlaps(raw, _MUST_ESCAPE) else raw), True
    size = (
        2 if 0xC2 <= lead < 0xE0 else 3 if 0xE0 <= lead < 0xF0 else 4 if 0xF0 <= lead < 0xF5 else 0
    )
    if not size or any(not 0x80 <= b < 0xC0 for b in pending[1:]):
        return (), False
    value = lead & (0x7F >> size)
    for b in pending[1:]:
        value = value << 6 | b & 0x3F
    missing = 6 * (size - len(pending))
    shortest = {2: 0x80, 3: 0x800, 4: 0x10000}[size]  # rejects overlong encodings
    lo, hi = max(value << missing, shortest), min((value + 1 << missing) - 1, 0x10FFFF)
    return (cs.from_ranges([(lo, hi)]) if lo <= hi else ()), missing == 0


# -------------------------------------------------------------------- grammar


class Grammar:
    """A compiled constraint.  Build one with a ``from_*`` class method."""

    def __init__(self) -> None:
        self._nodes: dict[tuple, Node] = {}
        self._rules: dict[tuple, Node] = {}
        self._expand: Callable[[tuple], Node] = lambda key: self.empty
        self._simpler: Callable[[tuple], tuple] = lambda key: key
        self._shortest: Callable[[Node], bytes] | None = None
        self.empty = self._make("empty")
        self.eps = self._make("eps")
        self.start = self.eps

    # ------------------------------------------------------------ public API

    @classmethod
    def from_schema(
        cls, schema: Any, *, whitespace: int = 16, property_order: str = "schema"
    ) -> Grammar:
        """JSON documents that are valid against ``schema`` (a dict, bool or JSON text).

        ``whitespace`` is the most white space allowed at each point between
        tokens; 0 forces compact output and gives the longest forced runs.

        ``property_order`` is "schema" to keep declared properties in the order
        they are written, or "any" to accept every order.
        """
        if property_order not in ("schema", "any"):
            raise ValueError("property_order must be 'schema' or 'any'")
        if isinstance(schema, (str, bytes)):
            # Decimal keeps bounds like 0.1234567890123456789 exactly as written.
            schema = json.loads(schema, parse_float=Decimal)
        self = cls()
        rules = _JsonRules(self, Schema(schema), whitespace, property_order == "any")
        self._expand, self._simpler = rules.expand, rules.simpler
        self.start = rules.value(rules.schema.root)
        if self.start is self.empty:
            raise SchemaError("no JSON value satisfies this schema")
        return self

    @classmethod
    def from_regex(cls, source: str) -> Grammar:
        """Text that ``source`` (ECMA-262 syntax) matches from beginning to end."""
        self = cls()
        self.start = self.text(pattern.fullmatch(source))
        if self.start is self.empty:
            raise SchemaError(f"no text matches {source!r}")
        return self

    @classmethod
    def from_choices(cls, choices: Iterable[str]) -> Grammar:
        """Exactly one of the given strings."""
        self = cls()
        self.start = self.alt(*(self.literal(c.encode()) for c in choices))
        if self.start is self.empty:
            raise SchemaError("no choices given")
        return self

    def matches(self, text: str | bytes) -> bool:
        """Is this a complete, valid output?"""
        node = self.start
        for byte in text.encode() if isinstance(text, str) else text:
            node = self.step(node, byte)
        return self.nullable(node)

    def shortest(self, state: Node | None = None) -> bytes:
        """The fewest bytes that turn ``state`` into a complete output."""
        if self._shortest is None:
            from .shortest import Shortest

            self._shortest = Shortest(self, self._simpler)
        return self._shortest(self.start if state is None else state)

    # ---------------------------------------------------------- constructors

    def _make(self, op: str, *args) -> Node:
        key = (op, *args)
        node = self._nodes.get(key)
        return (
            node
            if node is not None
            else self._nodes.setdefault(key, Node(op, args, len(self._nodes)))
        )

    def literal(self, data: bytes) -> Node:
        return self._make("lit", data) if data else self.eps

    def text(self, regex: Regex, quoted: bool = False, pending: bytes = b"") -> Node:
        """Characters matching ``regex``, UTF-8 encoded.

        With ``quoted`` they are the inside of a JSON string, escapes and closing
        quote included.  ``pending`` holds the bytes of an unfinished character.
        """
        if not pending:
            if rx.is_empty(regex):
                return self.empty
            if regex is rx.EPS and not quoted:
                return self.eps
        return self._make("text", regex, quoted, pending)

    def cat(self, *parts: Node) -> Node:
        out = self.eps
        for part in reversed(parts):
            out = self._cat2(part, out)
        return out

    def _cat2(self, a: Node, b: Node) -> Node:
        if a is self.empty or b is self.empty:
            return self.empty
        if a is self.eps:
            return b
        if b is self.eps:
            return a
        if a.op == "cat":
            return self._cat2(a.args[0], self._cat2(a.args[1], b))
        return self._make("cat", a, b)

    def alt(self, *parts: Node) -> Node:
        items: dict[Node, None] = {}
        for part in parts:
            if part.op == "alt":
                items.update(dict.fromkeys(part.args))
            elif part is not self.empty:
                items[part] = None
        if len(items) < 2:
            return next(iter(items), self.empty)
        return self._make("alt", *sorted(items, key=lambda node: node.serial))

    def rule(self, *key) -> Node:
        """A reference that is expanded the first time a byte reaches it."""
        return self._make("rule", *key)

    def expand(self, node: Node) -> Node:
        body = self._rules.get(node.args)
        if body is None:
            body = self._rules[node.args] = self._expand(node.args)
        return body

    # ----------------------------------------------------------- derivatives

    def nullable(self, node: Node) -> bool:
        """May the output end here?"""
        op = node.op
        if op == "text":
            regex, quoted, pending = node.args
            return not quoted and not pending and regex.nullable
        if op == "cat":
            return self.nullable(node.args[0]) and self.nullable(node.args[1])
        if op == "alt":
            return any(self.nullable(p) for p in node.args)
        if op == "rule":
            return self.nullable(self.expand(node))
        return op == "eps"

    def step(self, node: Node, byte: int) -> Node:
        """The state after ``byte``; the empty state if it is not allowed."""
        after = node._next.get(byte)
        if after is None:
            after = node._next[byte] = self._derive(node, byte)
        return after

    def _derive(self, node: Node, byte: int) -> Node:
        op, args = node.op, node.args
        if op == "lit":
            return self.literal(args[0][1:]) if args[0][0] == byte else self.empty
        if op == "text":
            regex, quoted, pending = args
            return self._derive_text(regex, quoted, pending, byte)
        if op == "cat":
            after = self._cat2(self.step(args[0], byte), args[1])
            if self.nullable(args[0]):
                after = self.alt(after, self.step(args[1], byte))
            return after
        if op == "alt":
            return self.alt(*(self.step(p, byte) for p in args))
        if op == "rule":
            return self.step(self.expand(node), byte)
        return self.empty

    def _derive_text(self, regex: Regex, quoted: bool, pending: bytes, byte: int) -> Node:
        if quoted and not pending and byte == 0x22:
            return self.eps if regex.nullable else self.empty
        pending += bytes((byte,))
        fits, complete = decode(pending, quoted)
        if not cs.overlaps(fits, rx.live_chars(regex)):
            return self.empty
        if not complete:
            return self.text(regex, quoted, pending)
        return self.text(rx.step(regex, fits[0][0]), quoted)

    def first_bytes(self, node: Node) -> bytes:
        """The bytes allowed next."""
        if node._first is None:
            allowed = (b for b in range(256) if self.step(node, b) is not self.empty)
            node._first = bytes(allowed)
        return node._first


# ------------------------------------------------------------------ JSON text


class _JsonRules:
    """Turns the shapes of a schema into grammar rules, on demand."""

    def __init__(self, grammar: Grammar, schema: Schema, whitespace: int, any_order: bool):
        self.g = grammar
        self.schema = schema
        self.any_order = any_order
        self.ws = grammar.text(rx.repeat(rx.chars(cs.of(" \t\n\r")), 0, whitespace))

    def lit(self, text: str) -> Node:
        return self.g.literal(text.encode())

    def value(self, term: Term) -> Node:
        return self.g.rule("value", term) if term in self.schema.satisfiable else self.g.empty

    def expand(self, key: tuple) -> Node:
        kind, *args = key
        return getattr(self, "_" + kind)(*args)

    def simpler(self, key: tuple) -> tuple:
        """A rule with fewer alternatives but an equally short completion.

        Writing properties in a different order never makes an object shorter, and
        skipping those orders avoids visiting every subset of them.
        """
        return ("members", False, *key[2:]) if key[0] == "members" else key

    def _value(self, term: Term) -> Node:
        good = self.schema.satisfiable
        shapes = (s for s in self.schema.shapes(term) if self.schema.fits(s, good))
        return self.g.alt(*(self._shape(s) for s in shapes))

    def _shape(self, shape: Shape) -> Node:
        g = self.g
        if isinstance(shape, Null):
            return self.lit("null")
        if isinstance(shape, Bool):
            return self.lit("true" if shape.value else "false")
        if isinstance(shape, Num):
            return g.text(nums.simplify(shape.regex))
        if isinstance(shape, Str):
            return g.cat(self.lit('"'), g.text(shape.regex, quoted=True))
        if isinstance(shape, Arr):
            return g.cat(self.lit("["), self.ws, g.rule("items", shape, 0))
        members = g.rule("members", self.any_order, shape, 0, shape.lo, shape.hi, False, False)
        return g.cat(self.lit("{"), self.ws, members)

    # "items" is what may follow once `count` array items have been written.

    def _items(self, shape: Arr, count: int) -> Node:
        g = self.g
        options = []
        if count >= shape.lo:
            options.append(self.lit("]"))
        if shape.hi is None or count < shape.hi:
            # Past every bound the count stops mattering, so stop counting.
            settled = shape.hi is None and count >= max(shape.lo, len(shape.prefix), 1)
            after = g.rule("items", shape, count if settled else count + 1)
            comma = g.cat(self.lit(","), self.ws) if count else g.eps
            options.append(g.cat(comma, self.value(shape.item(count)), self.ws, after))
        return g.alt(*options)

    # "members" is what may follow inside an object.  `gone` is the bit set of named
    # properties already written or passed over, `need` how many more distinct ones
    # minProperties asks for, and `room` how many more maxProperties allows.  An
    # unnamed property might repeat an earlier one, so only the first (`extra`)
    # counts towards `need`.

    def _members(
        self, any_order: bool, shape: Obj, gone: int, need: int, room: int | None, extra: bool,
        started: bool,
    ) -> Node:  # fmt: skip
        g, good = self.g, self.schema.satisfiable
        unnamed = [(names, t) for names, t in shape.unnamed() if t in good]
        free = [i for i, (_, t) in enumerate(shape.props) if t in good and not gone >> i & 1]
        missing = {i for i in free if shape.props[i][0] in shape.required}
        options = [] if missing or need else [self.lit("}")]

        def member(key: Node, term: Term, now_gone: int, fresh: bool, now_extra: bool) -> None:
            left = [i for i in free if not now_gone >> i & 1]
            now_need = max(need - fresh, 0)
            now_room = None if room is None else room - 1
            if now_need > len(left) + (bool(unnamed) and not now_extra):
                return  # minProperties could no longer be reached
            if now_room is not None and now_room < max(now_need, len(missing.intersection(left))):
                return  # maxProperties would leave no space for what is required
            comma = g.cat(self.lit(","), self.ws) if started else g.eps
            state = (now_gone, now_need, now_room, now_extra and now_need > 0, True)
            after = g.rule("members", any_order, shape, *state)
            colon = g.cat(self.ws, self.lit(":"), self.ws)
            options.append(g.cat(comma, key, colon, self.value(term), self.ws, after))

        for i in free:
            name, term = shape.props[i]
            passed = 1 << i if any_order else (2 << i) - 1
            key = self.lit(json.dumps(name, ensure_ascii=False))
            member(key, term, gone | passed, True, extra)
            if i in missing and not any_order:
                return g.alt(*options)  # later properties have to wait for this one
        for names, term in unnamed:
            passed = 0 if any_order else (1 << len(shape.props)) - 1
            key = g.cat(self.lit('"'), g.text(names, quoted=True))
            member(key, term, gone | passed, not extra, True)
        return g.alt(*options)
