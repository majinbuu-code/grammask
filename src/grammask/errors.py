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
