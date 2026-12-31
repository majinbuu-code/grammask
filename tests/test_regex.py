"""The regex engine against Python's own `re`, on random patterns."""

import random
import re

import pytest

from grammask import SchemaError, UnsupportedError
from grammask import regex as rx
from grammask.pattern import fullmatch, search


def random_pattern(rng: random.Random, depth: int = 3) -> str:
    kind = rng.randrange(9 if depth else 2)
    if kind == 0:
        return rng.choice(["a", "b", "c", "."])
    if kind == 1:
        return rng.choice(["[ab]", "[^a]", "[b-c]", "a", r"\n"])
    inner = random_pattern(rng, depth - 1)
    if kind in (2, 3):
        return inner + random_pattern(rng, depth - 1)
    if kind == 4:
        return f"(?:{inner}|{random_pattern(rng, depth - 1)})"
    if kind == 5:
        return f"(?:{inner}){rng.choice(['*', '+', '?', '{2}', '{1,3}', '{2,}', '*?'])}"
    if kind == 6:
        return f"(?={inner}){random_pattern(rng, depth - 1)}"
    if kind == 7:
        return f"(?!{inner}){random_pattern(rng, depth - 1)}"
    return rng.choice([f"^{inner}", f"{inner}$", f"(?:^{inner}|{inner}$)"])


@pytest.mark.parametrize("seed", range(8))
def test_agrees_with_python(seed):
    rng = random.Random(seed)
    compared = 0
    while compared < 6_000:
        source = random_pattern(rng)
        try:
            ours_search, ours_full = search(source), fullmatch(source)
        except UnsupportedError:
            continue
        theirs = re.compile(source.replace("$", r"\Z"))  # Python's $ allows a final \n
        for _ in range(12):
            text = "".join(rng.choice("aabbc\n") for _ in range(rng.randrange(7)))
            compared += 1
            assert rx.matches(ours_search, text) == bool(theirs.search(text)), (source, text)
            assert rx.matches(ours_full, text) == bool(theirs.fullmatch(text)), (source, text)


@pytest.mark.parametrize("seed", range(4))
def test_emptiness_is_exact(seed):
    """`is_empty` must agree with trying every short string."""
    rng = random.Random(1000 + seed)
    texts = [""]
    for _ in range(5):
        texts += [t + c for t in texts for c in "ab" if len(t + c) <= 5]
    texts = sorted(set(texts))
    for _ in range(150):
        parts = [random_pattern(rng, 2).replace("c", "a").replace(".", "b") for _ in range(2)]
        try:
            x = rx.both(*(fullmatch(p) for p in parts), fullmatch("[ab]{0,5}"))
        except (UnsupportedError, SchemaError):
            continue
        assert rx.is_empty(x) == (not any(rx.matches(x, t) for t in texts)), parts


def test_password_rule():
    rule = search(r"^(?=.*\d)(?=.*[a-z])(?!.*password).{8,}$")
    assert rx.matches(rule, "correct4horse")
    assert not rx.matches(rule, "correcthorse")  # no digit
    assert not rx.matches(rule, "abc123")  # too short
    assert not rx.matches(rule, "password1234")


def test_contradictions_are_found():
    assert rx.is_empty(rx.both(fullmatch("a{3}"), fullmatch("a{5}")))
    assert rx.is_empty(rx.both(fullmatch("(aa)*b"), fullmatch("a(aa)*b")))
    assert not rx.is_empty(rx.both(fullmatch("(aa)*b"), fullmatch("(aaa)+b")))


def test_huge_bounds_are_lazy():
    x = fullmatch("[a-z]{0,1000000}")
    assert rx.matches(x, "hello")


def test_equal_expressions_are_one_object():
    assert rx.alt(rx.literal("x1"), rx.literal("y")) is rx.alt(rx.literal("y"), rx.literal("x1"))


@pytest.mark.parametrize("source", [r"\bword", r"(a)\1", "(?<=a)b", "a*^b", "(?:(?=a)b)*"])
def test_refuses_what_it_cannot_express(source):
    with pytest.raises(UnsupportedError):
        search(source)


@pytest.mark.parametrize("source", ["(", "a)", "*a", "a**", "[b-a]", "a{3,1}", r"\x1"])
def test_reports_malformed_patterns(source):
    with pytest.raises(SchemaError):
        search(source)
