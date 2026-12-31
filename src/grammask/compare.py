"""Does every document of one schema fit another?  If not, here is one that does not.

``counterexample(a, b)`` looks for a value that ``a`` accepts and ``b`` rejects.
Finding none is a proof: the search covers every way such a value could look.

A **goal** is a pair: a term of ``a`` to satisfy, and a set of terms of ``b`` to
avoid, *all* of them.  For text and numbers a goal is one regex, "in this one and
in none of those".  A composite value escapes a shape by breaking any one of its
conditions, so the search picks a condition to break for each shape and asks for
smaller goals inside.  Goals refer to each other in cycles when schemas are
recursive; the answers are the least fixpoint, found by going round until
nothing changes, because a counterexample is a finite document.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Any

from . import numbers as nums
from . import regex as rx
from .errors import UnsupportedError
from .regex import Regex
from .schema import TRUE, Arr, Bool, Null, Num, Obj, Schema, Shape, Str, Term
from .shortest import shortest_text

Goal = tuple[Term, frozenset[Term]]
NOTHING: frozenset[Term] = frozenset()

MAX_GOALS = 5_000
MAX_CASES = 20_000


def counterexample(narrow: Any, wide: Any) -> str | None:
    """A JSON document valid against ``narrow`` but not ``wide``; None if there is none.

    Raises ``UnsupportedError`` when a schema cannot be modelled exactly, or when
    the search would take too long.  It never guesses.
    """
    return _Search(_load(narrow), _load(wide)).run()


def _load(schema: Any) -> Schema:
    if isinstance(schema, Schema):
        return schema
    if isinstance(schema, (str, bytes)):
        schema = json.loads(schema, parse_float=Decimal)
    return Schema(schema)


@dataclass(frozen=True)
class _Members:
    """Decisions made so far about an object that has to escape several shapes."""

    avoid: tuple[tuple[str, frozenset[Term]], ...] = ()  # properties that must be there
    absent: frozenset[str] = frozenset()
    extra: tuple[tuple[Regex, Term, frozenset[Term]], ...] = ()  # unnamed ones: names, value
    lo: int = 0
    hi: int | None = None


class _Search:
    def __init__(self, a: Schema, b: Schema):
        self.a, self.b = a, b
        self.root: Goal = (a.root, frozenset([b.root]))
        self.found: dict[Goal, str] = {}
        self.waiting: dict[Goal, dict[Goal, None]] = {self.root: {}}  # who asked for a goal
        self.fresh: list[Goal] = [self.root]  # never attempted
        self.again: dict[Goal, None] = {}  # worth another attempt: an answer has come in
        self.goal = self.root
        self.disjoint: dict[tuple[Term, Term], bool] = {}
        self.cases = 0

    def run(self) -> str | None:
        while self.root not in self.found:
            if self.fresh:
                self.goal = self.fresh.pop()
            elif self.again:
                self.goal = next(iter(self.again))
                del self.again[self.goal]
            else:
                return None
            self.cases = 0
            if (text := self._attempt(*self.goal)) is not None:
                self.found[self.goal] = text
                self.again.pop(self.goal, None)
                self.again |= {g: None for g in self.waiting[self.goal] if g not in self.found}
        return self.found[self.root]

    def _ask(self, term: Term, avoid: frozenset[Term] = NOTHING) -> str | None:
        """The answer to a smaller goal, if it is known already."""
        goal = (term, avoid)
        if goal not in self.waiting:
            if TRUE in avoid:
                return None
            if len(self.waiting) >= MAX_GOALS:
                raise UnsupportedError("these schemas are too large to compare")
            self.waiting[goal] = {}
            self.fresh.append(goal)
        self.waiting[goal][self.goal] = None
        return self.found.get(goal)

    def _attempt(self, term: Term, avoid: frozenset[Term]) -> str | None:
        a, b = self.a, self.b
        others = {s: None for t in avoid for s in b.shapes(t) if b.fits(s, b.satisfiable)}
        best = None
        for shape in a.shapes(term):
            if a.fits(shape, a.satisfiable):
                text = self._escape(shape, [s for s in others if type(s) is type(shape)])
                best = _shorter(best, text)
        return best

    def _escape(self, shape: Shape, others: list) -> str | None:
        """A value of ``shape`` that fits none of ``others``, which have the same type."""
        if isinstance(shape, (Null, Bool)):
            text = "null" if isinstance(shape, Null) else json.dumps(shape.value)
            return None if shape in others else text
        if isinstance(shape, (Num, Str)):
            regexes = [other.regex for other in others]
            if nums.JSON_NUMBER in regexes or shape.regex in regexes:
                return None
            # Exponents only occur where any number will do, and a number written
            # with one always has a plain spelling too.
            own = nums.DECIMAL if shape.regex is nums.JSON_NUMBER else shape.regex
            rest = rx.both(own, *map(rx.negate, regexes))
            if rx.is_empty(rest):
                return None
            if isinstance(shape, Num):
                return shortest_text(nums.simplify(rest), quoted=False).decode()
            return '"' + shortest_text(rest, quoted=True).decode()
        if isinstance(shape, Arr):
            return self._escape_arrays(shape, others)
        return self._escape_objects(shape, [s for s in others if not self._apart(shape, s)])

    def _apart(self, shape: Obj, other: Obj) -> bool:
        """Do both require a property that cannot have the same value, like a tag?"""
        for name in shape.required & other.required:
            mine, theirs = shape.value(name), other.value(name)
            if mine is None or theirs is None:
                return True
            if (mine, theirs) not in self.disjoint:
                self.disjoint[mine, theirs] = not any(
                    _overlap(s, t) for s in self.a.shapes(mine) for t in self.b.shapes(theirs)
                )
            if self.disjoint[mine, theirs]:
                return True
        return False

    def _count_case(self) -> None:
        self.cases += 1
        if self.cases > MAX_CASES:
            raise UnsupportedError("these schemas have too many alternatives to compare")

    # ---------------------------------------------------------------- arrays

    def _escape_arrays(self, shape: Arr, others: list[Arr]) -> str | None:
        # Past every prefix all positions are alike, so one spare per shape is enough.
        prefix = max(len(s.prefix) for s in (shape, *others))
        positions = prefix + len(others)
        best = None

        def choose(i: int, avoid: dict[int, frozenset[Term]], lo: int, hi: int | None) -> None:
            nonlocal best
            self._count_case()
            if hi is not None and lo > hi:
                return
            if i == len(others):
                parts = [self._ask(shape.item(p), avoid.get(p, NOTHING)) for p in range(lo)]
                if None not in parts:
                    best = _shorter(best, f"[{','.join(map(str, parts))}]")
                return
            other = others[i]
            if other.lo:
                choose(i + 1, avoid, lo, _least(hi, other.lo - 1))
            if other.hi is not None:
                choose(i + 1, avoid, max(lo, other.hi + 1), hi)
            for p in range(positions):
                if p > prefix and p - 1 not in avoid:
                    break  # using a later spare first would only repeat a case
                if self._ask(shape.item(p), frozenset([other.item(p)])) is not None:
                    now = {**avoid, p: avoid.get(p, NOTHING) | {other.item(p)}}
                    choose(i + 1, now, max(lo, p + 1), hi)

        choose(0, {}, shape.lo, shape.hi)
        return best

    # --------------------------------------------------------------- objects

    def _escape_objects(self, shape: Obj, others: list[Obj]) -> str | None:
        named = dict.fromkeys(name for s in (shape, *others) for name, _ in s.props)
        unnamed = rx.negate(rx.alt(*map(rx.literal, named)))
        best = None

        def choose(i: int, plan: _Members) -> None:
            nonlocal best
            self._count_case()
            if plan.hi is not None and plan.lo > plan.hi:
                return
            if i == len(others):
                best = _shorter(best, self._build(shape, plan, unnamed, list(named)))
                return
            for after in self._ways_out(shape, others[i], plan, unnamed, list(named)):
                choose(i + 1, after)

        choose(0, _Members(lo=shape.lo, hi=shape.hi))
        return best

    def _ways_out(
        self, shape: Obj, other: Obj, plan: _Members, unnamed: Regex, named: list[str]
    ) -> Iterator[_Members]:
        """Every single condition of ``other`` that the object could break."""
        avoid = dict(plan.avoid)
        if other.lo:
            yield replace(plan, hi=_least(plan.hi, other.lo - 1))
        if other.hi is not None:
            yield replace(plan, lo=max(plan.lo, other.hi + 1))
        for name in sorted(other.required - shape.required - avoid.keys()):
            yield replace(plan, absent=plan.absent | {name})
        for name in named:
            mine, theirs = shape.value(name), other.value(name)
            if mine is None or name in plan.absent:
                continue
            bad = NOTHING if theirs is None else frozenset([theirs])
            if self._ask(mine, bad) is not None:
                now = {**avoid, name: avoid.get(name, NOTHING) | bad}
                yield replace(plan, avoid=tuple(now.items()))
        closed = rx.negate(rx.alt(*(names for names, _ in other.rest)))
        for mine_names, mine in shape.rest:
            for names, theirs in (*other.rest, (closed, None)):
                region = rx.both(mine_names, names, unnamed)
                bad = NOTHING if theirs is None else frozenset([theirs])
                if rx.is_empty(region) or self._ask(mine, bad) is None:
                    continue
                yield replace(plan, extra=(*plan.extra, (region, mine, bad)))
                # Or let a property that is there for another shape break this one too.
                for k, (taken, value, before) in enumerate(plan.extra):
                    if not rx.is_empty(shared := rx.both(taken, region)):
                        merged = (shared, value, before | bad)
                        yield replace(plan, extra=(*plan.extra[:k], merged, *plan.extra[k + 1 :]))

    def _build(self, shape: Obj, plan: _Members, unnamed: Regex, named: list[str]) -> str | None:
        """Write the object down: what was decided, what is required, and filling."""
        avoid = dict(plan.avoid)
        members: dict[str, str | None] = {}
        order = [name for name, _ in shape.props]
        for name in dict.fromkeys((*order, *named)):
            if name in shape.required or name in avoid:
                term = shape.value(name)
                members[name] = None if term is None else self._ask(term, avoid.get(name, NOTHING))
        used = rx.EMPTY  # unnamed properties written so far
        for names, term, bad in plan.extra:
            left = rx.both(names, rx.negate(used))
            if rx.is_empty(left):
                raise UnsupportedError("too few property names to tell the schemas apart")
            name = shortest_text(left, quoted=False).decode()
            used = rx.alt(used, rx.literal(name))
            members[name] = self._ask(term, bad)
        if None in members.values():
            return None
        for name in named:
            if len(members) >= plan.lo:
                break
            term = shape.value(name)
            if name not in members and name not in plan.absent and term is not None:
                text = self._ask(term)
                if text is not None:
                    members[name] = text
        for names, term in shape.rest:
            while len(members) < plan.lo and (text := self._ask(term)) is not None:
                left = rx.both(names, unnamed, rx.negate(used))
                if rx.is_empty(left):
                    break
                name = shortest_text(left, quoted=False).decode()
                used = rx.alt(used, rx.literal(name))
                members[name] = text
        if len(members) < plan.lo or (plan.hi is not None and len(members) > plan.hi):
            return None
        pairs = (f"{json.dumps(k, ensure_ascii=False)}:{v}" for k, v in members.items())
        return "{" + ",".join(pairs) + "}"


def _shorter(a: str | None, b: str | None) -> str | None:
    return b if a is None else a if b is None else min(a, b, key=len)


def _least(a: int | None, b: int) -> int:
    return b if a is None else min(a, b)


def _overlap(a: Shape, b: Shape) -> bool:
    """Might a value fit both?  Exact for scalars; yes for any two arrays or objects."""
    if isinstance(a, (Num, Str)) and isinstance(b, (Num, Str)):
        if nums.JSON_NUMBER in (a.regex, b.regex):
            return type(a) is type(b)
        return type(a) is type(b) and not rx.is_empty(rx.both(a.regex, b.regex))
    return a == b if isinstance(a, (Null, Bool)) else type(a) is type(b)
