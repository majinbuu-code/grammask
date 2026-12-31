"""``counterexample`` against the reference validator: both of its answers are checked.

* a document it returns is valid against the first schema and not the second;
* when it returns None, nothing the first schema generates is rejected by the second.
"""

import json
import random

import pytest
from helpers import random_output
from jsonschema import Draft202012Validator
from test_schema_fuzz import BEYOND_REFERENCE, random_schema, random_value

from grammask import Grammar, SchemaError, UnsupportedError, counterexample
from grammask.schema import Schema

MAPS = ("properties", "patternProperties", "dependentSchemas")
SCHEMAS = ("items", "additionalProperties", "propertyNames", "not", "if", "then", "else")


def nudge(schema, rng: random.Random):
    """The same schema with one keyword dropped, added or replaced somewhere."""
    if not isinstance(schema, dict) or not schema:
        return random_schema(rng, 0, refs=False)
    out = dict(schema)
    inner = [key for key in out if key in SCHEMAS or (key in MAPS and out[key])]
    if inner and rng.random() < 0.5:
        key = rng.choice(inner)
        if key in MAPS:
            name = rng.choice(list(out[key]))
            out[key] = {**out[key], name: nudge(out[key][name], rng)}
        else:
            out[key] = nudge(out[key], rng)
    elif rng.random() < 0.6:
        del out[rng.choice(list(out))]
    else:
        out |= rng.choice([{"minimum": 1}, {"maxLength": 2}, {"maxItems": 1}, {"required": ["a"]}])
    return out


@pytest.mark.parametrize("seed", range(8))
def test_both_answers_against_the_reference(seed):
    rng = random.Random(seed)
    proofs = witnesses = 0
    for _ in range(220):
        a = random_schema(rng, refs=False)
        b = nudge(a, rng) if rng.random() < 0.7 else random_schema(rng, refs=False)
        if not isinstance(b, dict):
            continue
        if rng.random() < 0.5:
            a, b = b, a
        first, second = Draft202012Validator(a), Draft202012Validator(b)
        about = f"{json.dumps(a)}\nagainst {json.dumps(b)}"
        try:
            found = counterexample(a, b)
        except UnsupportedError:
            continue
        except SchemaError as error:
            assert "without consuming" in str(error), about
            continue
        if found is not None:
            if not BEYOND_REFERENCE.search(found):
                assert first.is_valid(json.loads(found)), f"{found} is not valid: {about}"
                assert not second.is_valid(json.loads(found)), f"{found} is valid: {about}"
                witnesses += 1
            continue
        proofs += 1
        for value in [random_value(rng) for _ in range(30)]:
            assert not first.is_valid(value) or second.is_valid(value), f"{value}: {about}"
        try:
            grammar = Grammar.from_schema(a, property_order="any", whitespace=0)
        except SchemaError:
            continue  # nothing satisfies the first schema, so it is part of any other
        for _ in range(6):
            text = random_output(grammar, rng, soft_limit=60)
            if not BEYOND_REFERENCE.search(text):
                assert second.is_valid(json.loads(text)), f"{text}: {about}"
    assert proofs > 60 and witnesses > 30


@pytest.mark.parametrize("seed", range(4))
def test_accepts_agrees_with_the_reference(seed):
    rng = random.Random(1000 + seed)
    checked = 0
    for _ in range(200):
        document = random_schema(rng, refs=False)
        try:
            schema = Schema(document)
        except UnsupportedError:
            continue
        reference = Draft202012Validator(document)
        for value in [random_value(rng) for _ in range(20)]:
            about = f"{value!r} against {json.dumps(document)}"
            assert schema.accepts(value) == reference.is_valid(value), about
            checked += 1
    assert checked > 1000


def test_examples_are_small_and_real():
    whole = {"type": "integer"}
    assert counterexample(whole, {"minimum": 0}) == "-1"
    assert counterexample({**whole, "minimum": 3}, {"minimum": 0}) is None
    assert counterexample({"type": "string"}, {"maxLength": 3}) == '"0000"'
    assert counterexample({"type": "array", "items": whole}, {"minItems": 1}) == "[]"
    # Breaking two alternatives at once can take two different items.
    signs = [{"items": {"minimum": 0}}, {"items": {"maximum": 0}}]
    found = json.loads(counterexample({"type": "array", "items": whole}, {"anyOf": signs}))
    assert min(found) < 0 < max(found)


def test_recursive_schemas_are_compared_by_induction():
    def tree(**extra):
        node = {
            "type": "object",
            "properties": {"kids": {"type": "array", "items": {"$ref": "#"}, **extra}},
            "required": ["kids"],
            "additionalProperties": False,
        }
        return node

    assert counterexample(tree(), tree()) is None
    assert counterexample(tree(maxItems=1), tree()) is None
    assert json.loads(counterexample(tree(), tree(maxItems=1)))["kids"] == [{"kids": []}] * 2


def test_one_of_and_any_of_differ_only_where_branches_overlap():
    apart = [{"type": "string"}, {"type": "integer"}]
    assert counterexample({"anyOf": apart}, {"oneOf": apart}) is None
    overlap = [{"type": "number"}, {"type": "integer"}]
    assert counterexample({"anyOf": overlap}, {"oneOf": overlap}) == "0"


def test_refuses_what_it_cannot_decide():
    with pytest.raises(UnsupportedError):
        counterexample({"type": "array"}, {"uniqueItems": True})
