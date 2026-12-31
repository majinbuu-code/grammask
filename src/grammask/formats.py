"""``format`` values that can be enforced, as patterns.

Every string these accept is valid.  A few legal but exotic spellings are left
out on purpose, because nobody wants a model to pick them: leap seconds, lower
case ``t`` and ``z``, quoted or bracketed e-mail parts, and Punycode labels (whose
validity a pattern cannot check).  Formats not listed are refused, not ignored.
"""

from __future__ import annotations

from functools import cache

from .errors import UnsupportedError
from .pattern import fullmatch
from .regex import Regex, both

_LEAP = r"(?:\d\d(?:0[48]|[2468][048]|[13579][26])|(?:[02468][048]|[13579][26])00)"
_DATE = (
    r"(?:\d{4}-(?:(?:0[13578]|1[02])-(?:0[1-9]|[12]\d|3[01])"
    r"|(?:0[469]|11)-(?:0[1-9]|[12]\d|30)"
    r"|02-(?:0[1-9]|1\d|2[0-8]))"
    rf"|{_LEAP}-02-29)"
)
_TIME = r"(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d(?:\.\d+)?(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)"
_BYTE = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
_LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
_NO_PUNYCODE = r"(?!(?:[^]*[.@])?[^.@]{2}--)[^]*"
_IPV4 = rf"{_BYTE}(?:\.{_BYTE}){{3}}"
_HEX = r"[0-9A-Fa-f]{1,4}"
_LAST = rf"(?:{_HEX}:{_HEX}|{_IPV4})"  # the last 32 bits may be written as IPv4
_IPV6 = "|".join((  # RFC 3986: "::" stands for the groups that are left out
    rf"(?:{_HEX}:){{6}}{_LAST}",
    rf"::(?:{_HEX}:){{5}}{_LAST}",
    *(
        rf"(?:(?:{_HEX}:){{0,{n}}}{_HEX})?::" + rf"(?:{_HEX}:){{{4 - n}}}{_LAST}"
        for n in range(5)
    ),
    rf"(?:(?:{_HEX}:){{0,5}}{_HEX})?::{_HEX}",
    rf"(?:(?:{_HEX}:){{0,6}}{_HEX})?::",
))  # fmt: skip
_UNIT = r"[A-Za-z0-9._~!$&'()*+,;=-]|%[0-9A-Fa-f]{2}"
_PCHAR = rf"(?:{_UNIT}|[:@])"
_AUTHORITY = rf"(?:(?:{_UNIT}|:)*@)?(?:\[(?:{_IPV6})\]|(?:{_UNIT})*)(?::\d*)?"
_PATH = rf"{_PCHAR}+(?:/{_PCHAR}*)*"
_ATOM = r"[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+"

FORMATS: dict[str, tuple[str, ...]] = {
    "date": (_DATE,),
    "time": (_TIME,),
    "date-time": (f"{_DATE}T{_TIME}",),
    "duration": (
        # RFC 3339 does not let units be skipped: P1Y2D and PT1H2S are invalid.
        r"P(?!$)(?:\d+W|(?:\d+Y(?:\d+M(?:\d+D)?)?|\d+M(?:\d+D)?|\d+D)?"
        r"(?:T(?:\d+H(?:\d+M(?:\d+S)?)?|\d+M(?:\d+S)?|\d+S))?)",
    ),
    "uuid": (r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}",),
    "ipv4": (_IPV4,),
    "ipv6": (_IPV6,),
    "uri": (
        rf"[A-Za-z][A-Za-z0-9+.-]*:(?://{_AUTHORITY}(?:/{_PCHAR}*)*|/(?:{_PATH})?|{_PATH})?"
        rf"(?:\?(?:{_PCHAR}|[/?])*)?(?:#(?:{_PCHAR}|[/?])*)?",
    ),
    "hostname": (rf"{_LABEL}(?:\.{_LABEL})*", r"[^]{1,253}", _NO_PUNYCODE),
    "email": (
        rf"{_ATOM}(?:\.{_ATOM})*@{_LABEL}(?:\.{_LABEL})*",
        r"[^@]{1,64}@[^]{1,253}",
        _NO_PUNYCODE,
    ),
}


@cache
def format_regex(name: str) -> Regex:
    if name not in FORMATS:
        known = ", ".join(sorted(FORMATS))
        raise UnsupportedError(f"format {name!r} (supported: {known})")
    return both(*(fullmatch(p) for p in FORMATS[name]))
