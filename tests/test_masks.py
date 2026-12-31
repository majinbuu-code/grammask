"""The fast mask computation against trying every token byte by byte."""

import random

import pytest
from test_schema_fuzz import random_schema

from grammask import Grammar, GrammaskError, Matcher, Vocab
from grammask.vocab import Forest


def random_vocab(rng: random.Random) -> Vocab:
    """All single bytes, plus tokens that straddle JSON structure and characters."""
    pieces = ['"', '",', '":', "{", "}", "[", "]", ", ", ": ", " ", "\n", "a", "b", "ab", "名"]
    pieces += ["\\n", '\\"', "\\u00", "1", "0", "-", ".5", "12", "true", "null", "false", "aaa"]
    tokens = [bytes([b]) for b in range(256)]
    for _ in range(600):
        data = "".join(rng.choice(pieces) for _ in range(rng.randint(2, 6))).encode()
        cut = rng.randrange(4) if rng.random() < 0.3 else 0  # may split a character
        tokens.append(data[cut:] or b"a")
    rng.shuffle(tokens)
    return Vocab([*tokens, None, None], eos=len(tokens))


def by_hand(matcher: Matcher) -> list[int]:
    grammar, out = matcher.grammar, []
    for i, token in enumerate(matcher.vocab.tokens):
        state = matcher.state
        for byte in token or b"":
            state = grammar.step(state, byte)
        if (token and state is not grammar.empty) or (i in matcher.vocab.eos and matcher.complete):
            out.append(i)
    return out


@pytest.mark.parametrize("seed", range(8))
def test_masks_match_brute_force(seed):
    rng = random.Random(seed)
    vocab = random_vocab(rng)
    checked = 0
    while checked < 250:
        schema = random_schema(rng)
        try:
            grammar = Grammar.from_schema(schema, whitespace=rng.choice([0, 3]))
        except (GrammaskError, RecursionError):
            continue
        matcher = Matcher(grammar, vocab)
        for _ in range(25):
            allowed = matcher.allowed()
            assert allowed == by_hand(matcher), schema
            assert allowed, "dead end"
            checked += 1
            matcher.accept(rng.choice(allowed))
            if matcher.finished:
                break


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "string", "maxLength": 5},
        {"type": "string", "minLength": 3, "maxLength": 4},
        {"type": "string", "pattern": "^[ab名]{2,7}$"},
        {"type": "array", "items": {"type": "string", "minLength": 2}},
    ],
)
def test_length_buckets(schema):
    rng = random.Random(7)
    vocab = random_vocab(rng)
    for _ in range(12):
        matcher = Matcher(Grammar.from_schema(schema), vocab)
        while not matcher.finished and len(matcher.vocab._forests) < 5000:
            allowed = matcher.allowed()
            assert allowed == by_hand(matcher)
            matcher.accept(rng.choice(allowed))


def test_forest_merges_equal_remainders():
    vocab = Vocab([b"x1", b"y1", b"y12", None], eos=3)
    x, y = (child.positions[0] for child in vocab.root.children().values())
    merged = vocab.forest([x, y])
    assert isinstance(merged, Forest)
    assert list(merged.children()) == [ord("1")]
    assert vocab.to_ids(merged.children()[ord("1")].mask) == [0, 1]
