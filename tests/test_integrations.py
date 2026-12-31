"""Tokenizer loaders and the Hugging Face logits processor."""

import json
import random

import pytest
from jsonschema import Draft202012Validator
from test_matcher import PERSON

from grammask import Grammar, Matcher, Vocab

TEXT = ['{"name": "Ada", "age": 36}', "hello world, 你好世界", "def f(x): return x + 1"]


class FastTokenizer:
    """The few methods of `transformers.PreTrainedTokenizerFast` the loader uses."""

    def __init__(self, inner, eos: str):
        self.inner = inner
        self.eos_token_id = inner.token_to_id(eos)
        self.all_special_ids = [self.eos_token_id]

    def __len__(self):
        return self.inner.get_vocab_size()

    def convert_ids_to_tokens(self, ids):
        return [self.inner.id_to_token(i) for i in ids]


def build_bpe(alphabet: list[str], words: list[str], **options) -> FastTokenizer:
    """A small BPE model that merges each of ``words`` from left to right."""
    models = pytest.importorskip("tokenizers.models")
    from tokenizers import Tokenizer

    pieces, merges = ["<eos>", *alphabet], []
    for word in words:
        for i in range(1, len(word)):
            if word[: i + 1] not in pieces:
                merges.append((word[:i], word[i]))
                pieces.append(word[: i + 1])
    vocab = {piece: i for i, piece in enumerate(pieces)}
    return FastTokenizer(Tokenizer(models.BPE(vocab=vocab, merges=merges, **options)), "<eos>")


def byte_level() -> FastTokenizer:
    pre = pytest.importorskip("tokenizers.pre_tokenizers")
    words = ["name", "age", 'Ġ"', '":', '",', "Ġworld", "ä½ł"]  # the last one is "你"
    tokenizer = build_bpe(sorted(pre.ByteLevel.alphabet()), words)
    tokenizer.inner.pre_tokenizer = pre.ByteLevel(add_prefix_space=False)
    return tokenizer


def sentencepiece_style() -> FastTokenizer:
    pre = pytest.importorskip("tokenizers.pre_tokenizers")
    alphabet = [f"<0x{b:02X}>" for b in range(256)] + [chr(c) for c in range(0x21, 0x7F)]
    words = ["name", "age", '▁"', '":', '",', "▁world"]
    tokenizer = build_bpe([*alphabet, "▁", "你"], words, byte_fallback=True)
    tokenizer.inner.pre_tokenizer = pre.Metaspace(prepend_scheme="never")
    return tokenizer


@pytest.mark.parametrize("build", [byte_level, sentencepiece_style])
def test_loaded_vocabulary_spells_the_text(build):
    tokenizer = build()
    vocab = Vocab.from_hf(tokenizer, size=len(tokenizer) + 3)
    assert len(vocab) == len(tokenizer) + 3
    for text in TEXT:
        ids = tokenizer.inner.encode(text).ids
        assert b"".join(vocab.tokens[i] for i in ids).decode() == text
    matcher = Matcher(Grammar.from_schema(PERSON), vocab)
    for token in tokenizer.inner.encode(TEXT[0]).ids:
        assert matcher.is_allowed(token)
        matcher.accept(token)
    assert matcher.complete


def test_logits_processor_with_reordered_beams():
    torch = pytest.importorskip("torch")
    from grammask.hf import GrammarLogitsProcessor

    rng = random.Random(0)
    vocab = Vocab([bytes([b]) for b in range(256)] + [None] * 4, eos=256)
    grammar = Grammar.from_schema(PERSON, whitespace=0)
    processor = GrammarLogitsProcessor(grammar, vocab)
    prompt = 5
    ids = torch.zeros((4, prompt), dtype=torch.long)
    for _ in range(300):
        scores = processor(ids, torch.randn(len(ids), 264))
        scores[:, 256] += 2  # end soon after it becomes possible
        scores[:, [ord('"'), ord("}")]] += 4
        assert torch.isfinite(scores).any(dim=1).all()
        ids = torch.cat([ids, scores.argmax(dim=1, keepdim=True)], dim=1)
        ids = ids[[rng.randrange(4) for _ in range(4)]]  # what beam search does
        if (ids[:, -1] == 256).all():
            break
    for row in ids[:, prompt:].tolist():
        text = bytes(row[: row.index(256)])
        assert Draft202012Validator(PERSON).is_valid(json.loads(text))


@pytest.mark.parametrize(
    "options",
    [{"do_sample": True}, {"num_beams": 4}, {"do_sample": True, "num_beams": 3}],
    ids=["sampling", "beam search", "beam sampling"],
)
@pytest.mark.parametrize("seed", range(4))
def test_real_generate(options, seed):
    """`transformers.generate` on a tiny model with random weights."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from grammask.hf import GrammarLogitsProcessor

    pieces = [b'"}', b'","', b'"age":', b'{"name":"']
    vocab = Vocab([bytes([b]) for b in range(256)] + pieces + [None], eos=260)
    grammar = Grammar.from_schema(PERSON | {"properties": SHORT_FIELDS}, whitespace=0)
    torch.manual_seed(seed)
    config = transformers.GPT2Config(
        vocab_size=261, n_positions=128, n_embd=32, n_layer=2, n_head=2,
        bos_token_id=260, eos_token_id=260,
    )  # fmt: skip
    model = transformers.GPT2LMHeadModel(config).eval()
    prompt = torch.full((2, 3), 260)
    output = model.generate(
        prompt,
        attention_mask=torch.ones_like(prompt),
        max_new_tokens=100,
        pad_token_id=260,
        logits_processor=[GrammarLogitsProcessor(grammar, vocab)],
        **options,
    )
    for row in output[:, 3:].tolist():
        text = b"".join(vocab.tokens[t] for t in row[: row.index(260)])
        assert grammar.matches(text)
        assert Draft202012Validator(PERSON).is_valid(json.loads(text))


# Bounded, so that every generation ends well before the token limit.
SHORT_FIELDS = {
    "name": {"type": "string", "minLength": 1, "maxLength": 8},
    "age": {"type": "integer", "minimum": 0, "maximum": 150},
}
