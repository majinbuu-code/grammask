"""A regular-expression algebra built on Brzozowski derivatives.

The derivative of a language ``L`` by a character ``c`` is "whatever may still
follow once ``c`` has been read".  Differentiating an *expression* gives another
expression, so an expression is its own automaton state and no NFA or DFA is ever
constructed up front.

Two things fall out of this that classical NFA-based engines find hard:

* **Intersection and complement are ordinary operators.**  ``d(A & B)`` is
  ``d(A) & d(B)`` and ``d(~A)`` is ``~d(A)``.  Combining ``pattern`` with
  ``maxLength``, or saying "any key except these", needs no special machinery.
* **States are lazy.**  ``.{0,100000}`` costs nothing until characters are read.

Expressions are hash-consed: building the same one twice returns the same object,
so equality is identity and per-state results can be cached on the node.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Iterator
from itertools import count
from weakref import WeakValueDictionary

from . import charset as cs
from .charset import CharSet
from .errors import UnsupportedError

# Emptiness checks explore states; a schema needing more than this is refused.
MAX_STATES = 200_000

# A transition table: disjoint, sorted (lo, hi, target) intervals.  Characters
# in no interval lead to the empty language.
Arcs = tuple[tuple[int, int, "Regex"], ...]

_interned: WeakValueDictionary[tuple, Regex] = WeakValueDictionary()
_ids = count()


class Regex:
    """An immutable regular expression over Unicode code points.

    Build these with the functions below, never directly.
    """

    __slots__ = ("op", "args", "nullable", "plain", "id", "_arcs", "_empty", "_live", "__weakref__")

    op: str
    args: tuple
    nullable: bool  # does the language contain the empty string?
    plain: bool  # free of &, ~ and arithmetic, so only EMPTY itself is empty
    id: int  # creation order, used to sort operands
    # Computed on demand and kept for the lifetime of the node.
    _arcs: Arcs | None
    _empty: bool | None
    _live: CharSet | None

    def __repr__(self) -> str:
        return f"<Regex {show(self)}>"

    def __reduce__(self):
        raise TypeError("Regex objects are interned and cannot be pickled")


def _make(op: str, args: tuple, nullable: bool, plain: bool) -> Regex:
    # Children are interned, so hashing them by identity is hashing by structure.
    key = (op, *args)
    node = _interned.get(key)
    if node is None:
        node = Regex()
        node.op, node.args, node.nullable, node.plain = op, args, nullable, plain
        node.id = next(_ids)
        node._arcs = node._live = None
        node._empty = (op == "empty") if plain else None
        node = _interned.setdefault(key, node)
    return node


# --------------------------------------------------------------- constructors

EMPTY = _make("empty", (), False, True)  # matches nothing at all
EPS = _make("eps", (), True, True)  # matches only ""


def chars(charset: CharSet) -> Regex:
    return _make("chars", (charset,), False, True) if charset else EMPTY


def cat(*parts: Regex) -> Regex:
    out = EPS
    for part in reversed(parts):
        out = _cat2(part, out)
    return out


def _cat2(a: Regex, b: Regex) -> Regex:
    if a is EMPTY or b is EMPTY:
        return EMPTY
    if a is EPS:
        return b
    if b is EPS:
        return a
    if (a is ANYTHING and b.nullable) or (b is ANYTHING and a.nullable):
        return ANYTHING
    if a.op == "cat":  # keep concatenation right-nested so equal strings share a shape
        return _cat2(a.args[0], _cat2(a.args[1], b))
    return _make("cat", (a, b), a.nullable and b.nullable, a.plain and b.plain)


def alt(*parts: Regex) -> Regex:
    items: dict[Regex, None] = {}
    single: list[CharSet] = []
    for part in _flatten("alt", parts):
        if part is ANYTHING:
            return ANYTHING
        if part.op == "chars":
            single.append(part.args[0])
        elif part is not EMPTY:
            items[part] = None
    if single:
        items[chars(cs.union(*single))] = None
    if EPS in items and any(p.nullable for p in items if p is not EPS):
        del items[EPS]
    if len(items) < 2:
        return next(iter(items), EMPTY)
    args = tuple(sorted(items, key=_by_id))
    return _make("alt", args, any(p.nullable for p in args), all(p.plain for p in args))


def both(*parts: Regex) -> Regex:
    """Intersection."""
    items: dict[Regex, None] = {}
    single: list[CharSet] = []
    for part in _flatten("both", parts):
        if part is EMPTY:
            return EMPTY
        if part.op == "chars":
            single.append(part.args[0])
        elif part is not ANYTHING:
            items[part] = None
    if single:
        charset = single[0]
        for other in single[1:]:
            charset = cs.intersect(charset, other)
        if not charset:
            return EMPTY
        items[chars(charset)] = None
    if not items:
        return ANYTHING
    if EPS in items:
        return EPS if all(p.nullable for p in items) else EMPTY
    if any(p.op == "not" and p.args[0] in items for p in items):
        return EMPTY
    if len(items) == 1:
        return next(iter(items))
    args = tuple(sorted(items, key=_by_id))
    return _make("both", args, all(p.nullable for p in args), False)


def negate(x: Regex) -> Regex:
    if x.op == "not":
        return x.args[0]
    if x is EMPTY:
        return ANYTHING
    if x is ANYTHING:
        return EMPTY
    return _make("not", (x,), not x.nullable, False)


def repeat(x: Regex, lo: int = 0, hi: int | None = None) -> Regex:
    if hi == 0 or x is EPS:
        return EPS
    if x is EMPTY:
        return EPS if lo == 0 else EMPTY
    if x.nullable:
        lo = 0
    if (lo, hi) == (1, 1):
        return x
    if x.op == "repeat" and x.args[1:] == (0, None):
        return x
    return _make("repeat", (x, lo, hi), lo == 0, x.plain)


def optional(x: Regex) -> Regex:
    return alt(EPS, x)


def literal(text: str) -> Regex:
    return cat(*(chars(((ord(c), ord(c)),)) for c in text))


def multiple_of(divisor: int, places: int = 0) -> Regex:
    """Decimal numerals ``digits[.digits]`` whose value is a multiple of
    ``divisor / 10**places``.

    This is a leaf with its own derivative (long division, one digit at a time),
    which shows the algebra is open to anything that can define one.
    """
    return _multiple(divisor, 0, places, "int")


def _multiple(divisor: int, rem: int, left: int, phase: str) -> Regex:
    # `left` counts the fractional digits that may still be non-zero.
    done = phase != "dot" and rem * 10**left % divisor == 0
    return _make("multiple", (divisor, rem, left, phase), done, False)


def _flatten(op: str, parts: Iterable[Regex]) -> Iterator[Regex]:
    for part in parts:
        if part.op == op:
            yield from part.args
        else:
            yield part


def _by_id(x: Regex) -> int:
    return x.id


ANY_CHAR = chars(cs.ANY)
ANYTHING = _make("repeat", (ANY_CHAR, 0, None), True, True)  # every string
DIGIT = chars(cs.of("0123456789"))


# ---------------------------------------------------------------- derivatives


def arcs(x: Regex) -> Arcs:
    """All derivatives of ``x`` at once, grouped by the characters that share one."""
    if x._arcs is None:
        x._arcs = _derive(x)
    return x._arcs


def _derive(x: Regex) -> Arcs:
    op, args = x.op, x.args
    if op == "chars":
        return tuple((lo, hi, EPS) for lo, hi in args[0])
    if op == "cat":
        head, tail = args
        first = _map(arcs(head), lambda t: _cat2(t, tail))
        return _merge([first, arcs(tail)], alt) if head.nullable else first
    if op == "alt":
        return _merge([arcs(p) for p in args], alt)
    if op == "both":
        return _merge([arcs(p) for p in args], both)
    if op == "not":
        return _merge([arcs(args[0])], lambda t: negate(t))
    if op == "repeat":
        body, lo, hi = args
        rest = repeat(body, max(lo - 1, 0), None if hi is None else hi - 1)
        return _map(arcs(body), lambda t: _cat2(t, rest))
    if op == "multiple":
        return _derive_multiple(*args)
    return ()  # empty, eps


def _derive_multiple(divisor: int, rem: int, left: int, phase: str) -> Arcs:
    out = []
    if phase == "int":
        out.append((0x2E, 0x2E, _multiple(divisor, rem, left, "dot")))
    for d in range(10):
        if phase == "int":
            target = _multiple(divisor, (rem * 10 + d) % divisor, left, "int")
        elif left:
            target = _multiple(divisor, (rem * 10 + d) % divisor, left - 1, "frac")
        elif d == 0:
            target = _multiple(divisor, rem, 0, "frac")
        else:
            break
        out.append((0x30 + d, 0x30 + d, target))
    return tuple(out)


def _map(table: Arcs, f) -> Arcs:
    return _tidy((lo, hi, f(t)) for lo, hi, t in table)


def _merge(tables: list[Arcs], combine) -> Arcs:
    """Overlay transition tables, combining targets wherever they overlap."""
    cuts = {0, 0xD800, 0xE000, 0x110000}
    for table in tables:
        for lo, hi, _ in table:
            cuts.add(lo)
            cuts.add(hi + 1)
    points = sorted(cuts)
    cursors = [0] * len(tables)
    out = []
    for lo, end in zip(points, points[1:]):
        if lo == 0xD800:
            continue
        targets = []
        for k, table in enumerate(tables):
            i = cursors[k]
            while i < len(table) and table[i][1] < lo:
                i += 1
            cursors[k] = i
            hit = i < len(table) and table[i][0] <= lo
            targets.append(table[i][2] if hit else EMPTY)
        out.append((lo, end - 1, combine(*targets)))
    return _tidy(out)


def _tidy(rows: Iterable[tuple[int, int, Regex]]) -> Arcs:
    out: list[tuple[int, int, Regex]] = []
    for lo, hi, target in rows:
        if target is EMPTY:
            continue
        if out and out[-1][2] is target and out[-1][1] + 1 == lo:
            out[-1] = (out[-1][0], hi, target)
        else:
            out.append((lo, hi, target))
    return tuple(out)


def step(x: Regex, cp: int) -> Regex:
    """The derivative of ``x`` by one code point."""
    table = arcs(x)
    i = bisect_right(table, cp, key=lambda row: row[0]) - 1
    return table[i][2] if i >= 0 and cp <= table[i][1] else EMPTY


# ------------------------------------------------------------------ decisions


def is_empty(x: Regex) -> bool:
    """True if no string at all matches ``x``.

    A mask that is right about the next token can still walk the model into a
    corner, e.g. ``a{3} & a{5}`` accepts an "a" and only then gets stuck.
    Deciding emptiness exactly is what rules those corners out.
    """
    if x._empty is not None:
        return x._empty
    parent: dict[Regex, Regex | None] = {x: None}
    stack = [x]
    while stack:
        node = stack.pop()
        if node.nullable or node._empty is False:
            alive: Regex | None = node
            while alive is not None:  # everything on the way here is alive too
                alive._empty = False
                alive = parent[alive]
            return False
        for _, _, target in arcs(node):
            if target not in parent and target._empty is not True:
                parent[target] = node
                stack.append(target)
        if len(parent) > MAX_STATES:
            raise UnsupportedError("pattern needs too many states to check for dead ends")
    for node in parent:
        node._empty = True
    return True


def live_chars(x: Regex) -> CharSet:
    """The characters that can come next without leading to a dead end."""
    if x._live is None:
        x._live = cs.from_ranges((lo, hi) for lo, hi, t in arcs(x) if not is_empty(t))
    return x._live


def matches(x: Regex, text: str) -> bool:
    for c in text:
        x = step(x, ord(c))
        if x is EMPTY:
            return False
    return x.nullable


# ------------------------------------------------------------------- printing


def words(x: Regex, limit: int) -> list[str] | None:
    """Every string that matches, shortest first; None if there are more than ``limit``."""
    out: list[str] = []
    front = [("", x)]
    while front:
        longer = []
        for text, here in front:
            if here.nullable:
                out.append(text)
            for lo, hi, target in arcs(here):
                if is_empty(target):
                    continue
                if hi - lo >= limit:
                    return None
                longer += [(text + chr(cp), target) for cp in range(lo, hi + 1)]
            if len(out) + len(longer) > limit:  # every prefix here leads to a word
                return None
        front = longer
    return out


def show(x: Regex) -> str:
    """A compact rendering for debugging; not guaranteed to be parseable."""
    op, args = x.op, x.args
    if op == "empty":
        return "∅"
    if op == "eps":
        return "ε"
    if op == "chars":
        if args[0] == cs.ANY:
            return "."
        body = "".join(
            _char(lo) if lo == hi else f"{_char(lo)}-{_char(hi)}" for lo, hi in args[0][:8]
        )
        single = len(args[0]) == 1 and args[0][0][0] == args[0][0][1]
        return body if single else f"[{body}{'…' if len(args[0]) > 8 else ''}]"
    if op == "cat":
        return "".join(show(p) for p in args)
    if op == "alt":
        return "(" + "|".join(show(p) for p in args) + ")"
    if op == "both":
        return "(" + "&".join(show(p) for p in args) + ")"
    if op == "not":
        return f"~({show(args[0])})"
    if op == "repeat":
        body, lo, hi = args
        inner = show(body) if body.op in ("chars", "alt", "both") else f"({show(body)})"
        if (lo, hi) == (0, None):
            return inner + "*"
        return f"{inner}{{{lo},{'' if hi is None else hi}}}"
    return f"<{args[1]} mod {args[0]}>"


def _char(cp: int) -> str:
    return chr(cp) if 0x20 < cp < 0x7F else f"\\u{{{cp:x}}}"
