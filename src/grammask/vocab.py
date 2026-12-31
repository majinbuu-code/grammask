"""Turns grammar states into sets of allowed tokens.

A tokenizer has 50,000 to 200,000 tokens, and a token rarely lines up with the
grammar: ``"}],`` closes a string, an object and an array and starts a new item.
Trying every token in every state is far too slow, so three ideas share the work:

1. **Prefix trie.**  Tokens are walked as a tree; a rejected byte prunes every
   token that starts the same way.
2. **Compositional scans.**  ``scan(state, trie)`` returns the tokens that fit
   *and* the trie positions where the state was completed mid-token.  For a stack
   ``top · rest`` the expensive part, scanning ``top``, does not depend on
   ``rest``, so "inside a string" is scanned once and reused at any depth.  Only
   the few leftover positions are scanned against ``rest``.
3. **Length buckets.**  ``.{0,100}`` and ``.{0,99}`` differ only for tokens of
   exactly 100 characters.  One scan that sorts tokens by length answers for
   every bound.

Token sets are Python integers used as bit sets: a union of 200,000-bit sets is
one ``|`` on 25 kB, at C speed.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from contextlib import suppress
from itertools import accumulate, compress
from operator import or_

from . import regex as rx
from .grammar import Grammar, Node

_CACHE_LIMIT = 20_000
_DIGIT_VALUES = bytes.maketrans(b"01", b"\0\1")


class Vocab:
    """The tokens of a model, as bytes, indexed by token id.

    ``None`` or ``b""`` marks ids that must never be generated, such as padding.
    ``eos`` lists the ids that end generation; they are allowed exactly when the
    output so far is complete.
    """

    def __init__(self, tokens: Sequence[bytes | None], eos: int | Iterable[int]):
        self.tokens = list(tokens)
        self.eos = frozenset([eos] if isinstance(eos, int) else eos)
        self.eos_mask = sum(1 << i for i in self.eos)
        if any(not 0 <= i < len(self.tokens) for i in self.eos):
            raise ValueError("eos id outside the vocabulary")
        self._build()

    def __len__(self) -> int:
        return len(self.tokens)

    # ---------------------------------------------------------------- loaders

    @classmethod
    def from_tiktoken(cls, encoding) -> Vocab:
        """From a ``tiktoken.Encoding``."""
        tokens: list[bytes | None] = [None] * encoding.n_vocab
        for i in range(encoding.n_vocab):
            with suppress(KeyError):  # ids are allowed to have gaps
                tokens[i] = encoding.decode_single_token_bytes(i)
        for text in encoding.special_tokens_set:
            tokens[encoding.encode_single_token(text)] = None
        return cls(tokens, encoding.eot_token)

    @classmethod
    def from_hf(cls, tokenizer, size: int | None = None) -> Vocab:
        """From a Hugging Face tokenizer.

        ``size`` is the width of the model's logits when that is larger than the
        tokenizer, as with padded embeddings.
        """
        pieces = tokenizer.convert_ids_to_tokens(range(len(tokenizer)))
        special = set(tokenizer.all_special_ids)
        # Byte-level BPE spells a space "Ġ"; SentencePiece spells it "▁".
        byte_level = any(p and "Ġ" in p for p in pieces)
        tokens: list[bytes | None] = []
        for i, piece in enumerate(pieces):
            if piece is None or i in special:
                tokens.append(None)
            elif byte_level:
                known = all(c in _BYTE_OF for c in piece)
                tokens.append(bytes(_BYTE_OF[c] for c in piece) if known else piece.encode())
            elif len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
                tokens.append(bytes((int(piece[3:5], 16),)))
            else:
                tokens.append(piece.replace("▁", " ").encode())
        tokens += [None] * ((size or 0) - len(tokens))
        return cls(tokens, tokenizer.eos_token_id)

    # ------------------------------------------------------------------- trie

    def _build(self) -> None:
        # The trie in depth-first order, as parallel lists.  The descendants of
        # position i are i+1 .. end[i]-1, so skipping a subtree is one assignment.
        self._byte = [0]
        self._depth = [0]
        self._end = [0]
        self._ids: list[tuple[int, ...]] = [()]
        path = [0]
        previous = b""
        live = ((t, i) for i, t in enumerate(self.tokens) if t and i not in self.eos)
        for token, token_id in sorted(live):
            shared = 0
            for a, b in zip(previous, token):
                if a != b:
                    break
                shared += 1
            for closed in path[shared + 1 :]:
                self._end[closed] = len(self._byte)
            del path[shared + 1 :]
            for depth in range(shared, len(token)):
                path.append(len(self._byte))
                self._byte.append(token[depth])
                self._depth.append(depth + 1)
                self._end.append(0)
                self._ids.append(())
            self._ids[path[-1]] += (token_id,)
            previous = token
        for closed in path:
            self._end[closed] = len(self._byte)
        self._height = max(self._depth)
        self._forests: dict[tuple[int, ...], Forest] = {}
        self.root = self.forest((0,))

    def forest(self, positions: Iterable[int]) -> Forest:
        key = tuple(sorted(set(positions)))
        found = self._forests.get(key)
        if found is None:
            if len(self._forests) >= _CACHE_LIMIT:
                self._forests.clear()
            found = self._forests[key] = Forest(self, key)
        return found

    def to_mask(self, ids: Iterable[int]) -> int:
        bits = bytearray(len(self.tokens) // 8 + 1)
        for i in ids:
            bits[i >> 3] |= 1 << (i & 7)
        return int.from_bytes(bits, "little")

    def to_ids(self, mask: int) -> list[int]:
        """The members of a bit set, in ascending order."""
        # The binary digits, lowest first, as bytes 0 and 1: all loops run in C.
        digits = format(mask, "b")[::-1].encode().translate(_DIGIT_VALUES)
        return list(compress(range(len(digits)), digits))


class Forest:
    """A set of trie positions, read as the trie of everything that may follow.

    After a scan stops inside many tokens at once, their remainders overlap
    heavily: ``"},`` and ``x"},`` both continue with ``},``.  Walking the
    positions together visits each distinct remainder once.
    """

    __slots__ = ("vocab", "positions", "mask", "_children")

    def __init__(self, vocab: Vocab, positions: tuple[int, ...]):
        self.vocab = vocab
        self.positions = positions
        self.mask = 0  # tokens that end exactly here
        for p in positions:
            for i in vocab._ids[p]:
                self.mask |= 1 << i
        self._children: dict[int, Forest] | None = None

    def children(self) -> dict[int, Forest]:
        if self._children is None:
            groups: dict[int, list[int]] = {}
            byte, end = self.vocab._byte, self.vocab._end
            for p in self.positions:
                child = p + 1
                while child < end[p]:
                    groups.setdefault(byte[child], []).append(child)
                    child = end[child]
            self._children = {b: self.vocab.forest(ps) for b, ps in groups.items()}
        return self._children


# Tokens that fit, and the positions left over where the state was completed.
Scan = tuple[int, tuple[int, ...]]


class Scanner:
    """Computes token masks for the states of one grammar over one vocabulary."""

    def __init__(self, grammar: Grammar, vocab: Vocab):
        self.grammar = grammar
        self.vocab = vocab
        self._scans: dict[tuple[Node, Forest], Scan] = {}
        self._buckets: dict[tuple, tuple[list[int], list[int], list[tuple[int, ...]]]] = {}

    def mask(self, state: Node) -> int:
        """The bit set of token ids allowed in ``state``."""
        allowed, _ = self.scan(state, self.vocab.root)
        return allowed | self.vocab.eos_mask if self.grammar.nullable(state) else allowed

    def scan(self, node: Node, forest: Forest) -> Scan:
        key = (node, forest)
        found = self._scans.get(key)
        if found is None:
            if len(self._scans) >= _CACHE_LIMIT:
                self._scans.clear()
            found = self._scans[key] = self._scan(node, forest)
        return found

    def _scan(self, node: Node, forest: Forest) -> Scan:
        op, args = node.op, node.args
        if op == "eps":
            return 0, forest.positions
        if op == "rule":
            return self.scan(self.grammar.expand(node), forest)
        if op == "alt":
            scans = [self.scan(part, forest) for part in args]
            mask = 0
            for allowed, _ in scans:
                mask |= allowed
            return mask, tuple({p for _, exits in scans for p in exits})
        if op == "cat":
            mask, exits = self.scan(args[0], forest)
            if not exits:
                return mask, ()
            more, exits = self.scan(args[1], self.vocab.forest(exits))
            return mask | more, exits
        if op == "text" and len(forest.positions) == 1:
            return self._scan_text(node, forest.positions[0])
        return self._walk(node, forest)

    def _walk(self, node: Node, forest: Forest) -> Scan:
        """The plain algorithm: follow the grammar and the trie side by side."""
        step, nullable, empty = self.grammar.step, self.grammar.nullable, self.grammar.empty
        mask = 0
        exits = list(forest.positions) if nullable(node) else []
        stack = [(node, forest)]
        while stack:
            state, here = stack.pop()
            for byte, child in here.children().items():
                after = step(state, byte)
                if after is empty:
                    continue
                mask |= child.mask
                if nullable(after):
                    exits += child.positions
                if after.op != "eps":
                    stack.append((after, child))
        return mask, self._open(exits)

    def _open(self, positions: Iterable[int]) -> tuple[int, ...]:
        """Positions with something left to read; the others are already counted."""
        end = self.vocab._end
        return tuple(p for p in positions if end[p] > p + 1)

    # ------------------------------------------------------------------- text

    def _scan_text(self, node: Node, root: int) -> Scan:
        regex, quoted, pending = node.args
        if regex.op == "chars":
            body, lo, hi = regex, 1, 1
        elif regex.op == "repeat" and regex.args[0].op == "chars":
            body, lo, hi = regex.args
        else:
            return self._scan_flat(node, root)
        within, closing, exits = self._by_length(body, quoted, pending, root)
        longest = len(within) - 1
        top = longest if hi is None else min(hi, longest)
        mask = within[top]
        for n in range(lo, top + 1):
            mask |= closing[n]
        return mask, tuple(p for n in range(lo, top + 1) for p in exits[n])

    def _scan_flat(self, node: Node, root: int) -> Scan:
        """``_walk`` for a single position, on the flat trie: no objects per node."""
        vocab, step, empty = self.vocab, self.grammar.step, self.grammar.empty
        nullable = self.grammar.nullable
        byte, depth, end, ids = vocab._byte, vocab._depth, vocab._end, vocab._ids
        base = depth[root]
        states = [node] * (vocab._height + 1)
        allowed: list[int] = []
        exits = [root] if nullable(node) else []
        i, stop = root + 1, end[root]
        while i < stop:
            level = depth[i] - base
            state = states[level - 1]
            after = state._next.get(byte[i]) or step(state, byte[i])
            if after is empty:
                i = end[i]
                continue
            allowed += ids[i]
            if nullable(after):
                exits.append(i)
                if after.op == "eps":
                    i = end[i]
                    continue
            states[level] = after
            i += 1
        return vocab.to_mask(allowed), self._open(exits)

    def _by_length(self, body: rx.Regex, quoted: bool, pending: bytes, root: int):
        """Scan ``body*`` once, sorting the results by how many characters were read.

        Returns three lists indexed by a number of characters n: the tokens that
        stay inside the text using at most n (an incomplete one counts), the tokens
        that end with its closing quote after exactly n, and the trie positions
        where it may end after exactly n.
        """
        key = (body, quoted, pending, root)
        if key in self._buckets:
            return self._buckets[key]
        vocab, grammar = self.vocab, self.grammar
        step, empty, eps = grammar.step, grammar.empty, grammar.eps
        loop = grammar.text(rx.repeat(body), quoted)
        start = grammar.text(rx.repeat(body), quoted, pending)
        byte, depth, end, ids = vocab._byte, vocab._depth, vocab._end, vocab._ids
        base = depth[root]
        size = vocab._height + 2
        states, lengths = [start] * size, [0] * size
        inside: list[list[int]] = [[] for _ in range(size)]
        closing: list[list[int]] = [[] for _ in range(size)]
        exits: list[list[int]] = [[] for _ in range(size)]
        if not quoted and not pending:
            exits[0].append(root)
        i, stop = root + 1, end[root]
        while i < stop:
            level = depth[i] - base
            state, n = states[level - 1], lengths[level - 1]
            after = state._next.get(byte[i]) or step(state, byte[i])
            if after is empty:
                i = end[i]
                continue
            if after is eps:  # the closing quote
                closing[n] += ids[i]
                exits[n].append(i)
                i = end[i]
                continue
            whole = after is loop
            inside[n + 1] += ids[i]  # an unfinished character still needs its place
            if whole and not quoted:
                exits[n + 1].append(i)
            states[level], lengths[level] = after, n + whole
            i += 1
        while size > 1 and not (inside[size - 1] or exits[size - 1]):
            size -= 1
        self._buckets[key] = (
            list(accumulate((vocab.to_mask(t) for t in inside[:size]), or_)),
            [vocab.to_mask(t) for t in closing[:size]],
            [self._open(e) for e in exits[:size]],
        )
        return self._buckets[key]


def _byte_alphabet() -> dict[str, int]:
    """GPT-2's printable stand-ins for raw bytes, inverted."""
    printable = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    table = {chr(b): b for b in printable}
    hidden = (b for b in range(256) if b not in printable)
    table.update({chr(256 + i): b for i, b in enumerate(hidden)})
    return table


_BYTE_OF = _byte_alphabet()
