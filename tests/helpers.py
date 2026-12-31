"""Shared by the tests: canonical JSON text and random generation."""

import json
import random
from decimal import Decimal

from grammask import Grammar
from grammask.numbers import to_decimal, to_text


def dumps(value) -> str:
    """JSON text with every value spelled the way grammask spells it.

    JSON has many spellings per number (1, 1.0, 1e0) and the engine deliberately
    offers a model only the plain one, so test data is normalised first.
    """
    if isinstance(value, (int, float, Decimal)) and not isinstance(value, bool):
        return to_text(to_decimal(value))
    if isinstance(value, list):
        return "[" + ", ".join(map(dumps, value)) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{dumps(k)}: {dumps(v)}" for k, v in value.items()) + "}"
    return json.dumps(value, ensure_ascii=False)


def random_output(grammar: Grammar, rng: random.Random, soft_limit: int = 150) -> str:
    """A random walk through the grammar.  Fails if it ever reaches a dead end."""
    state, out = grammar.start, bytearray()
    while len(out) < soft_limit:
        options = grammar.first_bytes(state)
        done = grammar.nullable(state)
        assert options or done, f"dead end after {bytes(out)!r}"
        if done and (not options or rng.random() < 0.3):
            return out.decode()
        ascii_only = bytes(b for b in options if b < 0x80)
        byte = rng.choice(ascii_only if ascii_only and rng.random() < 0.9 else options)
        state = grammar.step(state, byte)
        out.append(byte)
    return (out + grammar.shortest(state)).decode()
