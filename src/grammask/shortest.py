"""The shortest way to finish: what to append so that the output is valid *now*.

Generation stops at a token limit, and a JSON document cut off there is useless.
Knowing the shortest completion of every state lets a caller notice in time that
the budget is about to run out, and close the document properly.

For text this is Dijkstra over derivatives.  For a grammar it is a search with
iterative deepening: recursion always consumes a byte first, so a search limited
to ``n`` bytes terminates even on recursive schemas, and doubling ``n`` finds the
answer.  Both "the best is exactly this" and "nothing within n" are remembered.
"""

from __future__ import annotations

import heapq
import json
from collections.abc import Callable
from itertools import count

from . import charset as cs
from . import regex as rx
from .charset import CharSet
from .grammar import Grammar, Node, decode
from .regex import Regex

# Characters worth trying first, so that completions look sensible.
_NICE = cs.from_ranges([(0x30, 0x39), (0x41, 0x5A), (0x61, 0x7A)])
_PLAIN = cs.intersect(((0x20, 0x7E),), cs.complement(cs.of('"\\')))


def _encode(cp: int, quoted: bool) -> bytes:
    text = json.dumps(chr(cp), ensure_ascii=False)[1:-1] if quoted else chr(cp)
    return text.encode()


def _pick(charset: CharSet) -> int:
    """The character of a set that is cheapest to write."""
    for preferred in (_NICE, _PLAIN, ((0x20, 0x7F),)):
        if both := cs.intersect(charset, preferred):
            return both[0][0]
    return min((lo for lo, _ in charset), key=lambda cp: len(_encode(cp, True)))


def shortest_text(regex: Regex, quoted: bool) -> bytes:
    """The fewest bytes that spell a string of ``regex``, which must not be empty."""
    order = count()
    queue = [(0, next(order), regex, b"")]
    seen = set()
    while True:
        _, _, here, text = heapq.heappop(queue)
        if here in seen:
            continue
        seen.add(here)
        if here.nullable:
            return text + b'"' if quoted else text
        for lo, hi, target in rx.arcs(here):
            if target not in seen and not rx.is_empty(target):
                longer = text + _encode(_pick(((lo, hi),)), quoted)
                heapq.heappush(queue, (len(longer), next(order), target, longer))


class Shortest:
    def __init__(self, grammar: Grammar, simpler: Callable[[tuple], tuple]):
        self.grammar = grammar
        self._simpler = simpler
        self._text: dict[tuple[Regex, bool], bytes] = {}
        self._exact: dict[Node, bytes] = {}
        self._none_within: dict[Node, int] = {}

    def __call__(self, node: Node) -> bytes:
        limit = 16
        while (found := self._search(node, limit)) is None:
            limit *= 2
        return found

    def _search(self, node: Node, limit: int) -> bytes | None:
        """The shortest completion if it is at most ``limit`` bytes long."""
        if node in self._exact or limit <= self._none_within.get(node, -1):
            found = self._exact.get(node)
            return found if found is not None and len(found) <= limit else None
        if limit > 16 and (found := self._search(node, limit // 2)) is not None:
            return found  # a generous limit must not invite needlessly deep nesting
        out = b""
        # Follows the last part of each concatenation in a loop: a long array is a
        # long chain of those, and recursing into it would exhaust the stack.
        trail: list[tuple[Node, int]] = []
        while True:
            left = limit - len(out)
            tail = self._exact.get(node)
            if tail is None:
                if left <= self._none_within.get(node, -1):
                    break
                if node.op == "rule":
                    trail.append((node, len(out)))
                    node = self.grammar.expand(self.grammar.rule(*self._simpler(node.args)))
                    continue
                if node.op == "cat":
                    head = self._search(node.args[0], left)
                    if head is None:
                        break
                    trail.append((node, len(out)))
                    out += head
                    node = node.args[1]
                    continue
                tail = self._leaf(node, left)
            if tail is None or len(tail) > left:
                break
            out += tail
            self._exact[node] = tail
            for passed, start in trail:
                self._exact[passed] = out[start:]
            return out
        for passed, start in trail:
            self._none_within[passed] = max(self._none_within.get(passed, -1), limit - start)
        return None

    def _leaf(self, node: Node, limit: int) -> bytes | None:
        if node.op == "lit":
            return node.args[0]
        if node.op == "text":
            return self._finish_text(*node.args)
        if node.op == "alt":
            best = None
            for part in node.args:
                found = self._search(part, limit)
                if found is not None:
                    best, limit = found, len(found) - 1
                if limit < 0:
                    break
            return best
        return b""  # eps

    def _finish_text(self, regex: Regex, quoted: bool, pending: bytes) -> bytes:
        if not pending:
            key = (regex, quoted)
            if key not in self._text:
                self._text[key] = shortest_text(regex, quoted)
            return self._text[key]
        fits, _ = decode(pending, quoted)
        options = []
        for lo, hi, target in rx.arcs(regex):
            both = cs.intersect(((lo, hi),), fits)
            if both and not rx.is_empty(target):
                character = _encode(both[0][0], quoted)[len(pending) :]
                options.append(character + self._finish_text(target, quoted, b""))
        return min(options, key=len)
