"""Checking a reply while it arrives.

A hosted model writes JSON its own way: any white space, ``\\u4e2d`` for 中, ``1e2``
for 100.  The grammar knows exactly one spelling of everything.  So the reader
splits the text into tokens as it comes in, respells each one, and lets the
grammar step over the result.  The first character after which no valid document
is left raises a ``ViolationError`` with the place and a valid alternative, which
is early enough to stop paying for the rest of the reply.

Numbers and words are judged when they end, since ``1e2`` cannot be before then.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from copy import copy
from dataclasses import dataclass
from decimal import Decimal
from math import isinf
from typing import Any

from .errors import TruncatedError, ViolationError
from .grammar import Grammar
from .numbers import to_text

_BARE = frozenset("+-.0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_abcdefghijklmnopqrstuvwxyz")
_NUMBER = re.compile(r"-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?")
_MORE = frozenset(b"0123456789.eE+-")  # what can only be the rest of a number
_AFTER_VALUES = ("'}'", "']'", "','")
_ESCAPES = dict(zip('"\\/bfnrt', '"\\/\b\f\n\r\t'))
_HEX = frozenset("0123456789abcdefABCDEF")


@dataclass(frozen=True)
class Partial:
    """A reply that was cut off, closed so that it is valid.

    ``unfinished`` lists the places whose value the model did not write, or did not
    finish writing.  What stands there is filler: do not mistake it for an answer.
    """

    value: Any
    unfinished: tuple[str, ...]


class Reader:
    """Feed it the pieces of a reply; ``finish()`` returns the value."""

    def __init__(self, grammar: Grammar, finish: Callable[[Any], Any] = lambda value: value):
        self._grammar = grammar
        self._finish = finish
        self._state = grammar.start
        self._raw: list[str] = []
        self._kept = 0  # how many pieces of _raw the state accounts for
        self._bare = ""  # a number or word that has not ended yet
        self._apart = False  # white space since the last token?
        self._after_bare = False
        self._string = False
        self._escape = ""  # an escape sequence that has not ended yet
        self._stack: list[str | int | None] = []  # current key or index per container
        self._key: list[str] | None = None  # characters of a property name being read
        self._ended: list[str] | None = None  # places of values that end, when recorded

    @property
    def text(self) -> str:
        """Everything read so far."""
        return "".join(self._raw)

    @property
    def path(self) -> str:
        """The place being read, like ``$.items[2].name``."""
        return self._path(self._stack)

    @staticmethod
    def _path(steps: list[str | int | None]) -> str:
        out = "$"
        for step in steps:
            if isinstance(step, int):
                out += f"[{step}]"
            elif step is not None:
                out += f".{step}" if step.isidentifier() else f"[{json.dumps(step)}]"
        return out

    def feed(self, text: str) -> None:
        """Read the next piece.  Raises ``ViolationError`` as soon as nothing valid is left."""
        for char in text:
            self._raw.append(char)
            if self._string:
                self._in_string(char)
            elif char in _BARE:
                if self._after_bare and self._apart:
                    raise self._violation(f"{char!r} after a complete value")
                if not self._bare and not self._grammar.first_bytes(self._state):
                    raise self._violation(json.dumps(char))  # the document is complete
                self._bare += char
                continue  # not yet part of the state
            else:
                self._end_bare(1)
                if char in " \t\n\r":
                    self._apart, self._kept = True, len(self._raw)
                    continue
                self._after_bare = False
                self._structural(char)
            self._apart = False
            if not self._escape:
                self._kept = len(self._raw)

    def finish(self) -> Any:
        """The value, once the reply is over."""
        self._end_bare(0)
        if self._string or not self._grammar.nullable(self._state):
            raise TruncatedError("it is not a complete document", self.partial())
        return self._finish(json.loads(self.text))

    def partial(self) -> Partial | None:
        """What there is so far as a valid value; None if that is impossible."""
        rest = copy(self)
        rest._raw, rest._stack = self._raw[: self._kept], list(self._stack)
        rest._key = None if self._key is None else list(self._key)
        rest._bare = rest._escape = ""
        rest._ended = []
        try:
            rest.feed(self._grammar.shortest(self._state).decode())
            return Partial(rest.finish(), tuple(dict.fromkeys(rest._ended)))
        except ViolationError:  # a rule only the finished value can show
            return None

    # ---------------------------------------------------------------- tokens

    def _step(self, text: str, seen: str) -> None:
        state = self._state
        try:
            data = text.encode()
        except UnicodeEncodeError:
            raise self._violation("half of a surrogate pair") from None
        for byte in data:
            state = self._grammar.step(state, byte)
        if state is self._grammar.empty:
            raise self._violation(seen)
        self._state = state

    def _violation(self, seen: str) -> ViolationError:
        example = None
        if self._grammar.first_bytes(self._state):
            example = _first_part(self._grammar.shortest(self._state).decode(), self._string)
        # A bracket or comma is about the container, not about the value before it.
        steps = self._stack[:-1] if seen in _AFTER_VALUES else self._stack
        return ViolationError(self._path(steps), f"{seen} is not allowed here", example)

    def _done(self) -> None:
        if self._ended is not None:
            self._ended.append(self.path)

    def _end_bare(self, after: int) -> None:
        """Judge the number or word that ended ``after`` characters ago."""
        token = self._bare
        if not token:
            return
        self._bare = ""
        spelled = token
        if match := _NUMBER.fullmatch(token):
            if match[2] or match[3]:
                if len(match[3] or "") > 5 or isinf(float(token)):
                    raise ViolationError(self.path, f"{token[:40]} is out of range")
                spelled = to_text(Decimal(token))
            spelled = "0" if spelled == "-0" else spelled
        elif token not in ("true", "false", "null"):
            raise self._violation(json.dumps(token[:40]))
        before = self._state
        self._step(spelled, token)
        following = self._grammar.first_bytes(self._state)
        if following and _MORE.issuperset(following) and not self._grammar.nullable(self._state):
            self._state = before  # like 7 where only 70 would do
            raise self._violation(token)
        self._kept = len(self._raw) - after
        self._after_bare = True
        self._done()

    def _structural(self, char: str) -> None:
        self._step(char, "a text" if char == '"' else repr(char))
        if char == '"':
            self._string = True
            if self._stack and self._stack[-1] is None:
                self._key = []
        elif char in "{[":
            self._stack.append(None if char == "{" else 0)
        elif char in "}]":
            self._stack.pop()
            if char == "]":
                self._done()
        elif char == ",":
            step = self._stack[-1]
            self._stack[-1] = step + 1 if isinstance(step, int) else None

    def _in_string(self, char: str) -> None:
        if self._escape:
            self._escape += char
            char = self._unescape()
            if self._escape:
                return
        elif char == "\\":
            self._escape = char
            return
        elif char == '"':
            self._step(char, "the end of the text")
            self._string = False
            if self._key is None:
                self._done()
            else:
                self._stack[-1], self._key = "".join(self._key), None
            return
        elif char < " ":
            raise self._violation("a control character inside a text")
        self._step(json.dumps(char, ensure_ascii=False)[1:-1], json.dumps(char, ensure_ascii=False))
        if self._key is not None:
            self._key.append(char)

    def _unescape(self) -> str:
        """The character spelled by the escape sequence, once it is complete."""
        escape = self._escape
        if escape[1] != "u":
            if escape[1] not in _ESCAPES:
                raise self._violation(f"the escape {escape!r}")
            self._escape = ""
            return _ESCAPES[escape[1]]
        for i, char in enumerate(escape):
            if i % 6 > 1 and char not in _HEX or i in (6, 7) and char != "\\u"[i - 6]:
                raise self._violation(f"the escape {escape!r}")
        if len(escape) == 6 and not 0xD800 <= int(escape[2:], 16) < 0xDC00 or len(escape) == 12:
            self._escape = ""
            units = bytes.fromhex(escape.replace("\\u", ""))
            try:
                return units.decode("utf-16-be")
            except UnicodeDecodeError:
                raise self._violation("half of a surrogate pair") from None
        return ""


def _first_part(text: str, in_string: bool) -> str:
    """What valid JSON goes on with: a symbol, a value, or a property with its value."""
    if text[:1] in ("]", "}", ":"):
        return text[0]
    whole = '"' * in_string + text
    read = json.JSONDecoder().raw_decode
    end = read(whole, whole.startswith(","))[1]
    if whole[end : end + 1] == ":":
        end = read(whole, end + 1)[1]
    return whole[in_string:end]
