"""Sets of Unicode code points, stored as sorted, disjoint, inclusive ranges.

A character class such as ``[^"\\\\]`` covers over a million code points but only
three or four ranges, so every operation here is linear in the number of ranges.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable

CharSet = tuple[tuple[int, int], ...]

# Surrogates are not characters: no valid UTF-8 text contains one.
ANY: CharSet = ((0x0, 0xD7FF), (0xE000, 0x10FFFF))
NONE: CharSet = ()


def from_ranges(ranges: Iterable[tuple[int, int]]) -> CharSet:
    """Sort, merge and clip arbitrary ranges into canonical form."""
    merged: list[tuple[int, int]] = []
    for lo, hi in sorted(ranges):
        if merged and lo <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return intersect(tuple(merged), ANY)


def of(chars: str) -> CharSet:
    return from_ranges((ord(c), ord(c)) for c in chars)


def union(*sets: CharSet) -> CharSet:
    return from_ranges(r for s in sets for r in s)


def intersect(a: CharSet, b: CharSet) -> CharSet:
    out: list[tuple[int, int]] = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if lo <= hi:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tuple(out)


def complement(s: CharSet) -> CharSet:
    out: list[tuple[int, int]] = []
    start = 0
    for lo, hi in s:
        if start < lo:
            out.append((start, lo - 1))
        start = hi + 1
    if start <= 0x10FFFF:
        out.append((start, 0x10FFFF))
    return intersect(tuple(out), ANY)


def contains(s: CharSet, cp: int) -> bool:
    i = bisect_right(s, (cp, 0x110000)) - 1
    return i >= 0 and cp <= s[i][1]


def overlaps(a: CharSet, b: CharSet) -> bool:
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i][1] < b[j][0]:
            i += 1
        elif b[j][1] < a[i][0]:
            j += 1
        else:
            return True
    return False
