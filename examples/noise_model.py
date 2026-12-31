"""A model with no idea what it is doing still writes valid JSON.

    python examples/noise_model.py

The "model" returns random logits.  Without a grammar it prints garbage; with one,
every document fits the schema, even though each is cut off at a token limit.
No dependencies and no downloads: this is also the shortest complete example of
a sampling loop.
"""

import json
import random

from grammask import Grammar, Matcher, Vocab

SCHEMA = {
    "type": "object",
    "properties": {
        "tool": {"enum": ["search", "calculator", "send_email"]},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "when": {"type": "string", "format": "date"},
        "password": {"type": "string", "pattern": r"^(?=.*\d)(?=.*[A-Z])[A-Za-z\d]{8,12}$"},
        "steps": {"type": "array", "items": {"$ref": "#/$defs/step"}, "minItems": 1},
    },
    "required": ["tool", "confidence", "when", "password", "steps"],
    "additionalProperties": False,
    "$defs": {
        "step": {
            "type": "object",
            "properties": {
                "id": {"type": "integer", "minimum": 1, "maximum": 99},
                "substeps": {"type": "array", "items": {"$ref": "#/$defs/step"}, "maxItems": 2},
            },
            "required": ["id"],
            "additionalProperties": False,
        }
    },
}

# A toy vocabulary: every printable character, plus some multi-character tokens.
PIECES = [chr(c) for c in range(0x20, 0x7F)] + ['{"', '":', '",', '"}', "]}", "}]", "search", "20"]
VOCAB = Vocab([p.encode() for p in PIECES] + [None], eos=len(PIECES))


def random_logits(rng: random.Random) -> list[float]:
    return [rng.gauss(0, 1) for _ in range(len(VOCAB))]


def generate(matcher: Matcher, rng: random.Random, max_tokens: int) -> str:
    out = b""
    for left in reversed(range(max_tokens)):
        logits = random_logits(rng)
        token = max(matcher.allowed(), key=logits.__getitem__)
        if token in VOCAB.eos or not matcher.fits(token, left):
            break
        matcher.accept(token)
        out += VOCAB.tokens[token]
    return (out + matcher.completion()).decode()  # at most max_tokens in total


def main() -> None:
    rng = random.Random(7)
    noise = (max(range(len(PIECES)), key=random_logits(rng).__getitem__) for _ in range(60))
    print("unconstrained:\n ", "".join(PIECES[i] for i in noise))

    print("\nconstrained:")
    start = Matcher(Grammar.from_schema(SCHEMA, whitespace=0), VOCAB)
    for _ in range(4):
        text = generate(start.fork(), rng, max_tokens=160)
        json.loads(text)  # would raise if anything were wrong
        print(" ", text)


if __name__ == "__main__":
    main()
