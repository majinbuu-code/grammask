"""Compiles ECMA-262 patterns, the dialect JSON Schema's ``pattern`` uses.

Every construct is compiled together with its *continuation*: the expression for
everything that comes after it.  With the rest of the input in hand, zero-width
assertions stop being special:

* ``$``        means the rest is empty:      ``rest & ε``
* ``(?=x)``    means the rest starts with x: ``rest & x.*``
* ``(?!x)``    is its complement:            ``rest & ~(x.*)``

So the usual password rule ``^(?=.*\\d)(?=.*[a-z]).{8,}$`` is simply three
expressions intersected.
"""

from __future__ import annotations

import sys
import unicodedata
from dataclasses import dataclass
from functools import cache, lru_cache

from . import charset as cs
from . import regex as rx
from .charset import CharSet
from .errors import SchemaError, UnsupportedError
from .regex import ANYTHING, EPS, Regex

_DIGIT = cs.of("0123456789")
_WORD = cs.from_ranges([(0x30, 0x39), (0x41, 0x5A), (0x5F, 0x5F), (0x61, 0x7A)])
_NEWLINE = cs.of("\n\r\u2028\u2029")
_SPACE = cs.union(
    cs.of("\t\n\v\f\r \u00a0\u1680\u2028\u2029\u202f\u205f\u3000\ufeff"),
    ((0x2000, 0x200A),),
)
_CLASSES = {
    "d": _DIGIT,
    "D": cs.complement(_DIGIT),
    "w": _WORD,
    "W": cs.complement(_WORD),
    "s": _SPACE,
    "S": cs.complement(_SPACE),
}
_CONTROLS = {"t": "\t", "n": "\n", "r": "\r", "v": "\v", "f": "\f", "0": "\0"}
_LONG_CATEGORIES = {
    "Letter": "L", "Uppercase_Letter": "Lu", "Lowercase_Letter": "Ll", "Mark": "M",
    "Number": "N", "Decimal_Number": "Nd", "digit": "Nd", "Punctuation": "P",
    "Symbol": "S", "Separator": "Z", "Other": "C",
}  # fmt: skip


# --------------------------------------------------------------------- syntax


@dataclass(frozen=True)
class Chars:
    charset: CharSet


@dataclass(frozen=True)
class Seq:
    items: tuple


@dataclass(frozen=True)
class Alt:
    options: tuple


@dataclass(frozen=True)
class Repeat:
    body: object
    lo: int
    hi: int | None


@dataclass(frozen=True)
class Anchor:
    start: bool


@dataclass(frozen=True)
class Look:
    body: object
    negative: bool


class _Parser:
    def __init__(self, source: str):
        self.src = source
        self.pos = 0

    def peek(self, text: str) -> bool:
        return self.src.startswith(text, self.pos)

    def eat(self, text: str) -> bool:
        if self.peek(text):
            self.pos += len(text)
            return True
        return False

    def next(self) -> str:
        if self.pos >= len(self.src):
            raise SchemaError(f"pattern ends too early: {self.src!r}")
        self.pos += 1
        return self.src[self.pos - 1]

    def parse(self):
        tree = self.alternation()
        if self.pos < len(self.src):
            raise SchemaError(f"unbalanced ')' in pattern {self.src!r}")
        return tree

    def alternation(self):
        options = [self.sequence()]
        while self.eat("|"):
            options.append(self.sequence())
        return options[0] if len(options) == 1 else Alt(tuple(options))

    def sequence(self):
        items = []
        while self.pos < len(self.src) and self.src[self.pos] not in "|)":
            items.append(self.quantified())
        return items[0] if len(items) == 1 else Seq(tuple(items))

    def quantified(self):
        atom = self.atom()
        bounds = self.quantifier()
        if bounds is None:
            return atom
        if isinstance(atom, (Anchor, Look)):
            raise SchemaError(f"nothing to repeat in pattern {self.src!r}")
        self.eat("?")  # lazy or greedy, the set of matching strings is the same
        if self.quantifier() is not None:
            raise SchemaError(f"nothing to repeat in pattern {self.src!r}")
        return Repeat(atom, *bounds)

    def quantifier(self) -> tuple[int, int | None] | None:
        for symbol, bounds in (("*", (0, None)), ("+", (1, None)), ("?", (0, 1))):
            if self.eat(symbol):
                return bounds
        if not self.peek("{"):
            return None
        end = self.src.find("}", self.pos)
        lo, comma, hi = self.src[self.pos + 1 : max(end, 0)].partition(",")
        if not _is_number(lo) or (hi and not _is_number(hi)):
            return None  # a literal brace, as browsers treat it
        self.pos = end + 1
        low = int(lo)
        high = low if not comma else int(hi) if hi else None
        if high is not None and high < low:
            raise SchemaError(f"quantifier range out of order in pattern {self.src!r}")
        return low, high

    def atom(self):
        c = self.next()
        if c == "^":
            return Anchor(start=True)
        if c == "$":
            return Anchor(start=False)
        if c == ".":
            return Chars(cs.complement(_NEWLINE))
        if c == "(":
            return self.group()
        if c == "[":
            return Chars(self.char_class())
        if c == "\\":
            if self.peek("b") or self.peek("B"):
                raise UnsupportedError(f"word boundary \\b in pattern {self.src!r}")
            return Chars(self.escape())
        if c in "*+?":
            raise SchemaError(f"nothing to repeat in pattern {self.src!r}")
        return Chars(cs.of(c))

    def group(self):
        look = None
        if self.eat("?="):
            look = False
        elif self.eat("?!"):
            look = True
        elif self.peek("?<=") or self.peek("?<!"):
            raise UnsupportedError(f"lookbehind in pattern {self.src!r}")
        elif self.eat("?<"):
            while self.next() != ">":
                pass
        elif self.peek("?") and not self.eat("?:"):
            raise UnsupportedError(f"group modifier in pattern {self.src!r}")
        body = self.alternation()
        if not self.eat(")"):
            raise SchemaError(f"missing ')' in pattern {self.src!r}")
        return body if look is None else Look(body, look)

    def char_class(self) -> CharSet:
        negative = self.eat("^")
        parts: list[CharSet] = []
        while not self.eat("]"):
            low = self.class_atom()
            if self.peek("-") and not self.peek("-]"):
                self.pos += 1
                high = self.class_atom()
                if _size_one(low) and _size_one(high):
                    if high[0][0] < low[0][0]:
                        raise SchemaError(f"range out of order in pattern {self.src!r}")
                    parts.append(((low[0][0], high[0][0]),))
                else:  # as in [\w-.], where the dash stands for itself
                    parts += [low, cs.of("-"), high]
            else:
                parts.append(low)
        charset = cs.union(*parts)
        return cs.complement(charset) if negative else charset

    def class_atom(self) -> CharSet:
        c = self.next()
        if c != "\\":
            return cs.of(c)
        return cs.of("\b") if self.eat("b") else self.escape()

    def escape(self) -> CharSet:
        c = self.next()
        if c in _CLASSES:
            return _CLASSES[c]
        if c in "pP":
            return self.unicode_property(negative=c == "P")
        if c in _CONTROLS and not (c == "0" and self.peek_digit()):
            return cs.of(_CONTROLS[c])
        if c == "x":
            return self.code_point(self.hex(2))
        if c == "u":
            if self.eat("{"):
                end = self.src.find("}", self.pos)
                return self.code_point(self.hex(max(end - self.pos, 1), closing="}"))
            high = self.hex(4)
            if 0xD800 <= high < 0xDC00 and self.eat("\\u"):
                return self.code_point(0x10000 + ((high - 0xD800) << 10) + self.hex(4) - 0xDC00)
            return self.code_point(high)
        if c == "c":
            return cs.of(chr(ord(self.next()) % 32))
        if c.isdigit() or c == "k":
            raise UnsupportedError(f"back-reference in pattern {self.src!r}")
        return cs.of(c)

    def peek_digit(self) -> bool:
        return self.src[self.pos : self.pos + 1].isdigit()

    def hex(self, digits: int, closing: str = "") -> int:
        text = self.src[self.pos : self.pos + digits]
        self.pos += digits
        try:
            if len(text) != digits or not self.eat(closing):
                raise ValueError
            return int(text, 16)
        except ValueError:
            raise SchemaError(f"bad hex escape in pattern {self.src!r}") from None

    def code_point(self, cp: int) -> CharSet:
        if cp > 0x10FFFF:
            raise SchemaError(f"code point out of range in pattern {self.src!r}")
        return cs.from_ranges([(cp, cp)])

    def unicode_property(self, negative: bool) -> CharSet:
        end = self.src.find("}", self.pos)
        if not self.eat("{") or end < 0:
            raise SchemaError(f"bad \\p escape in pattern {self.src!r}")
        name = self.src[self.pos : end].removeprefix("General_Category=").removeprefix("gc=")
        self.pos = end + 1
        charset = _category(_LONG_CATEGORIES.get(name, name))
        if not charset:
            raise UnsupportedError(f"Unicode property {name!r} in pattern {self.src!r}")
        return cs.complement(charset) if negative else charset


def _is_number(text: str) -> bool:
    return text.isascii() and text.isdigit()


def _size_one(charset: CharSet) -> bool:
    return len(charset) == 1 and charset[0][0] == charset[0][1]


@cache
def _category(prefix: str) -> CharSet:
    return cs.from_ranges(
        (cp, cp)
        for cp in range(sys.maxunicode + 1)
        if unicodedata.category(chr(cp)).startswith(prefix)
    )


# ---------------------------------------------------------------- compilation


def _has(tree, kind) -> bool:
    """Does ``tree`` contain a node of this kind outside of lookaheads?"""
    if isinstance(tree, kind):
        return True
    if isinstance(tree, Seq):
        return any(_has(t, kind) for t in tree.items)
    if isinstance(tree, Alt):
        return any(_has(t, kind) for t in tree.options)
    return isinstance(tree, Repeat) and _has(tree.body, kind)


def _zero_width(tree) -> bool:
    if isinstance(tree, Seq):
        return all(_zero_width(t) for t in tree.items)
    if isinstance(tree, Alt):
        return all(_zero_width(t) for t in tree.options)
    return isinstance(tree, (Anchor, Look))


def _compile(tree, rest: Regex, at_start: bool) -> Regex:
    """The strings that match ``tree`` and then ``rest``."""
    if isinstance(tree, Chars):
        return rx.cat(rx.chars(tree.charset), rest)
    if isinstance(tree, Alt):
        if _has(tree, (Anchor, Look)):
            return rx.alt(*(_compile(t, rest, at_start) for t in tree.options))
        return rx.cat(rx.alt(*(_compile(t, EPS, False) for t in tree.options)), rest)
    if isinstance(tree, Seq):
        starts = []
        for item in tree.items:
            starts.append(at_start)
            at_start = at_start and _zero_width(item)
        for item, start in zip(reversed(tree.items), reversed(starts)):
            rest = _compile(item, rest, start)
        return rest
    if isinstance(tree, Repeat):
        if not _has(tree.body, (Anchor, Look)):
            return rx.cat(rx.repeat(_compile(tree.body, EPS, False), tree.lo, tree.hi), rest)
        if (tree.lo, tree.hi) == (0, 1):
            return rx.alt(rest, _compile(tree.body, rest, at_start))
        raise UnsupportedError("assertion inside a repeated group")
    if isinstance(tree, Look):
        ahead = _compile(tree.body, ANYTHING, at_start)
        return rx.both(rest, rx.negate(ahead) if tree.negative else ahead)
    if tree.start:
        return rest if at_start else rx.EMPTY
    return EPS if rest.nullable else rx.EMPTY


def _check_anchors(tree) -> None:
    """Refuse ``a*^b``: whether ``^`` holds there depends on what ``a*`` matched."""
    if isinstance(tree, Seq):
        maybe_moved = False
        for item in tree.items:
            if maybe_moved and _has(item, Anchor) and _has_start(item):
                raise UnsupportedError("'^' after an optional element")
            maybe_moved |= not _zero_width(item) and _compile(item, EPS, True).nullable
    for child in _children(tree):
        _check_anchors(child)


def _has_start(tree) -> bool:
    if isinstance(tree, Anchor):
        return tree.start
    return any(_has_start(t) for t in _children(tree))


def _children(tree) -> tuple:
    if isinstance(tree, Seq):
        return tree.items
    if isinstance(tree, Alt):
        return tree.options
    return (tree.body,) if isinstance(tree, (Repeat, Look)) else ()


@lru_cache(maxsize=512)
def search(pattern: str) -> Regex:
    """Strings in which ``pattern`` matches *somewhere*, as JSON Schema defines it."""
    tree = _Parser(pattern).parse()
    _check_anchors(tree)
    at_zero = _compile(tree, ANYTHING, at_start=True)
    later = _compile(tree, ANYTHING, at_start=False)
    if later is at_zero:  # no '^' anywhere
        return rx.cat(ANYTHING, later)
    return rx.alt(at_zero, rx.cat(rx.ANY_CHAR, ANYTHING, later))


@lru_cache(maxsize=512)
def fullmatch(pattern: str) -> Regex:
    """Strings that ``pattern`` matches from beginning to end."""
    tree = _Parser(pattern).parse()
    _check_anchors(tree)
    return _compile(tree, EPS, at_start=True)
