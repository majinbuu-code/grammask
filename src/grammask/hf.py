"""Logits processor for Hugging Face ``model.generate``.

Needs PyTorch, which is imported on first use so the core stays free of
dependencies.
"""

from __future__ import annotations

from .errors import RejectedError
from .grammar import Grammar, Node
from .matcher import Matcher
from .vocab import Vocab


class GrammarLogitsProcessor:
    """Restricts generation to ``grammar``.

    >>> generate(**inputs, logits_processor=[GrammarLogitsProcessor(grammar, vocab)])

    The state is looked up from the tokens themselves instead of being tracked per
    row, so beam search, which reorders and duplicates rows, works unchanged.
    Create a new processor for every call to ``generate``.
    """

    def __init__(self, grammar: Grammar, vocab: Vocab):
        self._matcher = Matcher(grammar, vocab)
        self._prompt: int | None = None
        # Generated ids -> state, or None once the sequence has ended or failed.
        self._states: dict[tuple[int, ...], Node | None] = {(): grammar.start}

    def __call__(self, input_ids, scores):
        import torch

        if self._prompt is None:
            self._prompt = input_ids.shape[1]
        rows = [tuple(row) for row in input_ids[:, self._prompt :].tolist()]
        # Only the previous step is ever needed to work out the next one.
        self._states = {row: self._advance(row) for row in rows}
        masks = []
        size = len(self._matcher.vocab) // 8 + 1
        for row in rows:
            state = self._states[row]
            vocab = self._matcher.vocab
            mask = vocab.eos_mask if state is None else self._matcher.scanner.mask(state)
            masks.append(mask.to_bytes(size, "little"))
        packed = torch.frombuffer(bytearray(b"".join(masks)), dtype=torch.uint8)
        bits = (packed.view(len(rows), size, 1) >> torch.arange(8, dtype=torch.uint8)) & 1
        allowed = bits.view(len(rows), -1).bool()[:, : scores.shape[-1]].to(scores.device)
        return scores.masked_fill(~allowed, float("-inf"))

    def _advance(self, row: tuple[int, ...]) -> Node | None:
        if row in self._states:
            return self._states[row]
        state = self._states[row[:-1]]
        if state is None:
            return None  # padding after the end
        matcher = self._matcher.fork()
        matcher.state = state
        try:
            matcher.accept(row[-1])
        except RejectedError:
            # Beam search needs a fixed number of candidates and, when fewer tokens
            # than that are allowed, fills up with forbidden ones.  Their score is
            # minus infinity, so they cannot win; let them end here.
            return None
        return None if matcher.finished else matcher.state
