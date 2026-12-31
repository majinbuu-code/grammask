"""Numeric languages against exact decimal arithmetic."""

import random
from decimal import Decimal

import pytest

from grammask import numbers as nums
from grammask import regex as rx


def spellings(value: Decimal) -> list[str]:
    text = nums.to_text(value)
    return [text, text + ("0" if "." in text else ".00")]


@pytest.mark.parametrize("seed", range(4))
def test_bounds_and_multiples(seed):
    rng = random.Random(seed)

    def number(limit: int) -> Decimal:
        return Decimal(rng.randint(-limit, limit)) / rng.choice([1, 10, 100, 1000])

    for _ in range(1500):
        bound = number(1200)
        value = rng.choice([bound, number(1300)])
        step = Decimal(rng.randint(1, 60)) / rng.choice([1, 10, 100])
        for text in spellings(value):
            facts = [
                (nums.at_least(bound), value >= bound),
                (nums.at_least(bound, strict=True), value > bound),
                (nums.at_most(bound), value <= bound),
                (nums.at_most(bound, strict=True), value < bound),
                (nums.equal_to(bound), value == bound),
                (nums.multiple_of(step), value % step == 0),
            ]
            for language, expected in facts:
                assert rx.matches(language, text) == expected, (text, bound, step)


def test_negative_zero_is_zero():
    zero = Decimal(0)
    assert rx.matches(nums.at_least(zero), "-0")
    assert rx.matches(nums.at_most(zero), "-0.0")
    assert not rx.matches(nums.at_most(zero, strict=True), "-0")


def test_impossible_ranges_are_empty():
    def between(lo, hi, step):
        bounds = rx.both(nums.at_least(Decimal(lo)), nums.at_most(Decimal(hi)))
        return rx.both(bounds, nums.multiple_of(Decimal(step)))

    assert rx.is_empty(between(11, 14, 5))
    assert not rx.is_empty(between(11, 15, 5))
