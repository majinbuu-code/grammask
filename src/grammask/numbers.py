"""Numeric constraints as languages of decimal numerals.

``minimum``, ``maximum`` and ``multipleOf`` are facts about values, but a model
writes digits.  Each bound becomes the language of numerals on the right side of
it, and combining bounds is intersection, so there is no case analysis for
"both bounds, different digit counts, one negative".

Languages here are closed under spelling: if ``5`` is in, so are ``5.0`` and
``5.00``.  That is what makes complement (for ``not``) mean "a different value"
rather than "a different way to write it".
"""

from __future__ import annotations

from decimal import Decimal

from . import regex as rx
from .errors import SchemaError, UnsupportedError
from .pattern import fullmatch
from .regex import DIGIT, EPS, Regex

# Everything JSON allows, exponents included.  Used only when nothing at all is
# asked of the number, because "1e2 <= 100" cannot be read off digit by digit.
JSON_NUMBER = fullmatch(r"-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?")
DECIMAL = fullmatch(r"-?(0|[1-9][0-9]*)(\.[0-9]+)?")
WHOLE = fullmatch(r"-?(0|[1-9][0-9]*)(\.0+)?")  # integers, by value
WHOLE_CANONICAL = fullmatch(r"-?(0|[1-9][0-9]*)")  # integers, as people write them

_MINUS = rx.literal("-")
_POINT = rx.literal(".")
_ZERO = rx.literal("0")
_DIGITS = rx.repeat(DIGIT)
_FRACTION = rx.optional(rx.cat(_POINT, rx.repeat(DIGIT, 1)))
_UNSIGNED = fullmatch(r"(0|[1-9][0-9]*)(\.[0-9]+)?")
_MAX_DIVISOR = 10_000


def to_text(value: Decimal) -> str:
    """The shortest plain decimal spelling: 5, 0.25, -3 (never 5.0 or 2E+1)."""
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def to_decimal(value: int | float | Decimal) -> Decimal:
    # str() is the number as the schema author wrote it, not its binary expansion.
    number = Decimal(str(value))
    if not number.is_finite():
        raise SchemaError(f"{value} is not a JSON number")
    return number


def at_least(bound: Decimal, *, strict: bool = False) -> Regex:
    if bound > 0:
        return _unsigned_above(bound, strict)
    # Every non-negative numeral qualifies, plus negatives of small magnitude.
    negative = rx.cat(_MINUS, _unsigned_below(bound.copy_negate(), strict))
    if bound == 0 and strict:
        return _unsigned_above(bound, strict)
    return rx.alt(_UNSIGNED, negative)


def at_most(bound: Decimal, *, strict: bool = False) -> Regex:
    # x <= b  is  -x >= -b, and negating a numeral only toggles its sign.
    # (copy_negate, because unary minus rounds to 28 digits.)
    if bound < 0:
        return rx.cat(_MINUS, _unsigned_above(bound.copy_negate(), strict))
    negative = rx.cat(_MINUS, _UNSIGNED if bound or not strict else _unsigned_above(bound, True))
    return rx.alt(negative, _unsigned_below(bound, strict))


def equal_to(value: Decimal) -> Regex:
    return rx.both(at_least(value), at_most(value))


def multiple_of(step: Decimal) -> Regex:
    if step <= 0:
        raise SchemaError("multipleOf must be greater than 0")
    whole, _, fraction = to_text(step).partition(".")
    divisor = int(whole + fraction)
    if divisor > _MAX_DIVISOR:
        raise UnsupportedError(f"multipleOf {step} needs too many states")
    magnitude = rx.multiple_of(divisor, places=len(fraction))
    return rx.both(DECIMAL, rx.cat(rx.optional(_MINUS), magnitude))


def _split(bound: Decimal) -> tuple[str, str]:
    whole, _, fraction = to_text(bound).partition(".")
    return whole, fraction


def _digit(lo: int, hi: int) -> Regex:
    return rx.chars(((0x30 + lo, 0x30 + hi),)) if lo <= hi else rx.EMPTY


def _unsigned_above(bound: Decimal, strict: bool) -> Regex:
    """Unsigned numerals >= bound (or > bound), for bound >= 0."""
    whole, fraction = _split(bound)
    n = len(whole)
    options = [rx.cat(_digit(1, 9), rx.repeat(DIGIT, n), _FRACTION)]  # more digits
    for i, d in enumerate(whole):  # same length, first difference at i
        lowest = max(int(d) + 1, 1) if i == 0 else int(d) + 1
        rest = rx.repeat(DIGIT, n - i - 1, n - i - 1)
        options.append(rx.cat(rx.literal(whole[:i]), _digit(lowest, 9), rest, _FRACTION))
    tails = [  # same whole part, so the fraction decides
        rx.cat(rx.literal(fraction[:i]), _digit(int(d) + 1, 9), _DIGITS)
        for i, d in enumerate(fraction)
    ]
    exact = rx.repeat(_ZERO)  # the bound itself, however many zeros follow
    beyond = rx.cat(exact, _digit(1, 9), _DIGITS)  # strictly past it
    tails.append(rx.cat(rx.literal(fraction), rx.alt(beyond, rx.EMPTY if strict else exact)))
    tail = rx.cat(_POINT, rx.both(rx.alt(*tails), rx.repeat(DIGIT, 1)))
    if not fraction and not strict:
        tail = rx.alt(EPS, tail)
    return rx.alt(*options, rx.cat(rx.literal(whole), tail))


def _unsigned_below(bound: Decimal, strict: bool) -> Regex:
    """Unsigned numerals <= bound (or < bound), for bound >= 0."""
    # The complement within unsigned numerals: no second round of casework.
    return rx.both(_UNSIGNED, rx.negate(_unsigned_above(bound, strict=not strict)))


def simplify(x: Regex) -> Regex:
    """Drop needless ``.0`` endings when the value can only be whole."""
    if rx.is_empty(rx.both(x, rx.negate(WHOLE))):
        return rx.both(x, WHOLE_CANONICAL)
    return x
