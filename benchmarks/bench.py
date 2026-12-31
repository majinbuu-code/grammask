"""Time per mask on a real 200,000-token vocabulary.

    uv run --with tiktoken benchmarks/bench.py

A "model" that picks random allowed tokens writes 40 documents per schema.  The
worst case is a state seen for the first time; the percentiles include those.
"""

import random
import statistics
import time

import tiktoken

from grammask import Grammar, Matcher, Vocab

SCHEMAS = {
    "flat record": {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer", "minimum": 0, "maximum": 150},
            "email": {"type": "string", "format": "email"},
            "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
        },
        "required": ["name", "age", "email", "tags"],
        "additionalProperties": False,
    },
    "bounded strings": {
        "type": "array",
        "items": {"type": "string", "minLength": 5, "maxLength": 60},
        "minItems": 2,
        "maxItems": 4,
    },
    "password with lookahead": {
        "type": "string",
        "pattern": r"^(?=.*\d)(?=.*[a-z])(?=.*[A-Z])[^\s]{12,40}$",
    },
    "recursive tree": {
        "type": "object",
        "properties": {
            "op": {"enum": ["add", "mul", "neg"]},
            "args": {
                "type": "array",
                "items": {"anyOf": [{"type": "number"}, {"$ref": "#"}]},
                "minItems": 1,
            },
        },
        "required": ["op", "args"],
        "additionalProperties": False,
    },
}
COLUMNS = ("compile", "p50", "p90", "p99", "worst")


def main() -> None:
    start = time.perf_counter()
    encoding = tiktoken.get_encoding("o200k_base")
    vocab = Vocab.from_tiktoken(encoding)
    print(f"vocabulary: {len(vocab):,} tokens, trie built in {time.perf_counter() - start:.1f} s\n")
    print(f"{'schema':<26}" + "".join(f"{title:>10}" for title in COLUMNS))
    for name, schema in SCHEMAS.items():
        start = time.perf_counter()
        grammar = Grammar.from_schema(schema)
        compiled = time.perf_counter() - start
        rng = random.Random(0)
        root, times = Matcher(grammar, vocab), []
        for _ in range(40):
            m = root.fork()
            for left in reversed(range(120)):
                start = time.perf_counter()
                mask = m.mask()
                times.append(time.perf_counter() - start)
                token = rng.choice(vocab.to_ids(mask))
                if token in vocab.eos or not m.fits(token, left):
                    break
                m.accept(token)
        cuts = statistics.quantiles(times, n=100)
        cells = [compiled, cuts[49], cuts[89], cuts[98], max(times)]
        print(f"{name:<26}" + "".join(f"{c * 1000:>10.3f}" for c in cells))
    print("\nall times in milliseconds")


if __name__ == "__main__":
    main()
