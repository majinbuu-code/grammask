"""The object a sampling loop talks to."""

from __future__ import annotations

from collections.abc import Iterable

from .errors import RejectedError
from .grammar import Grammar, Node
from .vocab import Scanner, Vocab


class Matcher:
    """Tracks one generation and says which tokens may come next.

    >>> m = Matcher(grammar, vocab)
    >>> while not m.finished:
    ...     token = sample(logits, m.mask())
    ...     m.accept(token)

    Matchers made with :meth:`fork` share all caches, so use one matcher per
    grammar and vocabulary and fork it for every sequence in a batch.
    """

    def __init__(self, grammar: Grammar, vocab: Vocab):
        self.grammar = grammar
        self.vocab = vocab
        self.scanner = Scanner(grammar, vocab)
        self.state: Node = grammar.start
        self.finished = False  # has an end-of-sequence token been accepted?

    def fork(self) -> Matcher:
        """An independent copy at the same position, in constant time."""
        twin = object.__new__(type(self))
        twin.__dict__.update(self.__dict__)
        return twin

    def reset(self) -> None:
        self.state = self.grammar.start
        self.finished = False

    # -------------------------------------------------------------- queries

    @property
    def complete(self) -> bool:
        """Is the output so far valid as it stands?"""
        return self.grammar.nullable(self.state)

    def mask(self) -> int:
        """Allowed token ids as a bit set: token ``i`` is allowed if bit ``i`` is 1.

        Never zero before :attr:`finished`, provided the vocabulary can spell every
        byte; some continuation always leads to a complete output.
        """
        return 0 if self.finished else self.scanner.mask(self.state)

    def allowed(self) -> list[int]:
        """Allowed token ids in ascending order."""
        return self.vocab.to_ids(self.mask())

    def is_allowed(self, token: int) -> bool:
        return self.mask() >> token & 1 == 1

    def forced(self) -> bytes:
        """Bytes that must come next whatever the model says; often ``b""``.

        Feeding these to the model as input instead of sampling them one token at
        a time is known as jump-forward decoding.
        """
        out = bytearray()
        state = self.state
        while not self.finished and not self.grammar.nullable(state):
            options = self.grammar.first_bytes(state)
            if len(options) != 1:
                break
            out += options
            state = self.grammar.step(state, options[0])
        return bytes(out)

    def completion(self) -> bytes:
        """The shortest text that would make the output valid; ``b""`` if it is.

        Use it to end cleanly at a token limit instead of returning broken JSON.
        """
        return b"" if self.finished else self.grammar.shortest(self.state)

    def fits(self, token: int, budget: int) -> bool:
        """After ``token``, could the output still be completed within ``budget``
        more tokens?  Assumes the vocabulary has a token for every byte."""
        twin = self.fork()
        twin.accept(token)
        return len(twin.completion()) <= budget

    # -------------------------------------------------------------- updates

    def accept(self, token: int) -> None:
        """Advance by one token; raises RejectedError and changes nothing if it is
        not allowed."""
        if self.finished:
            raise RejectedError("the output has already ended")
        if token in self.vocab.eos:
            if not self.complete:
                raise RejectedError("the output is not complete yet")
            self.finished = True
            return
        data = self.vocab.tokens[token]
        if not data:
            raise RejectedError(f"token {token} is not part of the output vocabulary")
        self.accept_bytes(data)

    def accept_bytes(self, data: bytes | Iterable[int]) -> None:
        """Advance by raw bytes, for example those returned by :meth:`forced`."""
        state = self.state
        for i, byte in enumerate(data):
            state = self.grammar.step(state, byte)
            if state is self.grammar.empty:
                raise RejectedError(f"byte {i} of {bytes(data)!r} is not allowed here")
        self.state = state
