"""Random schemas, compared with the `jsonschema` reference validator.

Two properties, which together say "the grammar is exactly the schema":

* sound:    everything the grammar can generate is valid;
* complete: every valid document is accepted, and every invalid one is not.
"""

import json
import random
import re

import pytest
from helpers import dumps, random_output
from jsonschema import Draft202012Validator

from grammask import Grammar, SchemaError, UnsupportedError

NAMES = ["a", "b", "ab", "名"]
TEXTS = ["", "a", "b", "ab", "aab", "abc", "名", 'q"\\\n', "2024-02-29"]
# Where the reference is the one that is off: it computes with floats, and in Python
# "." matches \r and the Unicode line separators, which ECMA-262 says it must not.
BEYOND_REFERENCE = re.compile(r"\d{12}|[eE][+-]?\d{3}|\\r|[\u2028\u2029]")
PATTERNS = ["^a", "b$", "^[ab]*$", "a.", "^(?=.*a)(?!.*c)", "^.{2}$"]


def random_value(rng: random.Random, depth: int = 2):
    kind = rng.randrange(7 if depth else 5)
    if kind == 0:
        return rng.choice([None, True, False])
    if kind in (1, 2):
        return rng.choice([rng.randint(-4, 12), rng.randint(-8, 24) / 2])
    if kind in (3, 4):
        return rng.choice(TEXTS)
    if kind == 5:
        return [random_value(rng, depth - 1) for _ in range(rng.randrange(4))]
    names = rng.sample(NAMES, rng.randrange(4))
    return {name: random_value(rng, depth - 1) for name in names}


def random_schema(rng: random.Random, depth: int = 2, refs: bool = True):
    def sub():
        return random_schema(rng, depth - 1, refs)

    if depth == 0:
        roll = rng.random()
        if roll < 0.12:
            return rng.choice([True, False])
        if roll < 0.2 and refs:
            return {"$ref": "#"}
    schema: dict = {}
    if rng.random() < 0.8:
        types = ["null", "boolean", "integer", "number", "string"]
        types += ["array", "object"] * (3 if depth else 1)
        picked = rng.sample(types, rng.choice([1, 1, 1, 2]))
        schema["type"] = picked[0] if len(set(picked)) == 1 else sorted(set(picked))
    optional = {
        "minimum": lambda: rng.randint(-3, 6),
        "exclusiveMaximum": lambda: rng.randint(0, 11) / 2,
        "multipleOf": lambda: rng.choice([2, 3, 0.5]),
        "minLength": lambda: rng.randrange(3),
        "maxLength": lambda: rng.randrange(1, 5),
        "pattern": lambda: rng.choice(PATTERNS),
        "enum": lambda: [random_value(rng, 1) for _ in range(rng.randint(1, 4))],
        "minItems": lambda: rng.randrange(3),
        "maxItems": lambda: rng.randrange(1, 4),
        "minProperties": lambda: rng.randrange(3),
        "maxProperties": lambda: rng.randrange(1, 4),
        "required": lambda: rng.sample(NAMES, rng.randrange(3)),
    }
    if depth:
        optional |= {
            "items": sub,
            "prefixItems": lambda: [sub() for _ in range(rng.randint(1, 2))],
            "properties": lambda: {n: sub() for n in rng.sample(NAMES, rng.randint(1, 3))},
            "additionalProperties": sub,
            "patternProperties": lambda: {rng.choice(PATTERNS): sub()},
            "propertyNames": lambda: {"pattern": rng.choice(PATTERNS)},
            "allOf": lambda: [sub(), sub()],
            "anyOf": lambda: [sub(), sub()],
            "oneOf": lambda: [sub(), sub()],
            "not": sub,
            "dependentRequired": lambda: {rng.choice(NAMES): [rng.choice(NAMES)]},
            "dependentSchemas": lambda: {rng.choice(NAMES): sub()},
        }
        if rng.random() < 0.15:
            schema |= {"if": sub(), "then": sub(), "else": sub()}
    for keyword in rng.sample(sorted(optional), rng.randint(1, 5)):
        schema[keyword] = optional[keyword]()
    return schema


@pytest.mark.parametrize("seed", range(12))
def test_grammar_is_exactly_the_schema(seed):
    rng = random.Random(seed)
    compiled = generated = valid = 0
    for _ in range(250):
        schema = random_schema(rng)
        validator = Draft202012Validator(schema)
        documents = [random_value(rng) for _ in range(25)]
        try:
            grammar = Grammar.from_schema(schema, property_order="any", whitespace=1)
        except UnsupportedError:
            continue
        except SchemaError as error:
            # A $ref that leads straight back to itself sends the reference into
            # endless recursion, so it is only asked about the other schemas.
            if "without consuming" not in str(error):
                accepted = [d for d in documents if validator.is_valid(d)]
                assert not accepted, f"called unsatisfiable: {json.dumps(schema)}"
            continue
        verdicts = [validator.is_valid(d) for d in documents]
        compiled += 1
        for document, verdict in zip(documents, verdicts):
            text = dumps(document)
            assert grammar.matches(text) == verdict, f"{text} against {json.dumps(schema)}"
            valid += verdict
        for _ in range(4):
            text = random_output(grammar, rng)
            if BEYOND_REFERENCE.search(text):
                continue
            assert validator.is_valid(json.loads(text)), f"{text} against {json.dumps(schema)}"
            generated += 1
    assert compiled > 100 and valid > 100 and generated > 400
