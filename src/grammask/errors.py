from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .reader import Partial


class GrammaskError(ValueError):
    """Base class for every error raised on purpose by this package."""


class UnsupportedError(GrammaskError):
    """The schema or pattern is valid, but this engine cannot enforce it exactly.

    Raised at compile time instead of quietly dropping the constraint.
    """


class SchemaError(GrammaskError):
    """The schema or pattern is malformed, or no value can ever satisfy it."""


class RejectedError(GrammaskError):
    """A token or byte was fed to a matcher that does not allow it."""


class ViolationError(RejectedError):
    """A reply breaks the schema.  Says where, and what would have been fine."""

    def __init__(self, path: str, problem: str, example: str | None = None):
        self.path = path
        self.problem = problem
        self.example = example  # JSON that would have been valid there
        self.reply = ""  # the text that was read, if it came from a model
        ending = f"; {example} would be" if example else ""
        super().__init__(f"{path}: {problem}{ending}")


class TruncatedError(GrammaskError):
    """The reply ended before it was complete, usually at a token limit."""

    def __init__(self, reason: str, partial: Partial | None = None):
        self.partial = partial
        super().__init__(f"the reply was cut off ({reason})")


class RefusedError(GrammaskError):
    """The model declined to answer."""
