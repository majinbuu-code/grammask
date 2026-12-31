"""Checking replies while they arrive."""

import json
import random
import re

import pytest
from helpers import dumps, random_output
from jsonschema import Draft202012Validator
from test_schema_fuzz import BEYOND_REFERENCE, random_schema, random_value

from grammask import (
    Grammar,
    Reader,
    SchemaError,
    TruncatedError,
    UnsupportedError,
    ViolationError,
)

PERSON = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "maxLength": 8},
        "age": {"type": "integer", "minimum": 0, "maximum": 120},
        "tags": {"type": "array", "items": {"type": "string"}},
        "ok": {"type": "boolean"},
    },
    "required": ["name", "age", "tags", "ok"],
    "additionalProperties": False,
}


def reader_for(schema) -> Reader:
    return Reader(Grammar.from_schema(schema, whitespace=0, property_order="any"))


def respell(value, rng: random.Random) -> str:
    """JSON text for the value, written as differently as JSON allows."""

    def gap():
        return "".join(rng.choices(" \t\n\r", k=rng.choice([0, 0, 1, 3])))

    def text(string):
        out = ""
        for char in string:
            if rng.random() < 0.3:
                units = char.encode("utf-16-be")
                out += "".join(f"\\u{units[i : i + 2].hex()}" for i in range(0, len(units), 2))
            else:
                out += json.dumps(char, ensure_ascii=False)[1:-1]
        return f'"{out}"'

    if isinstance(value, dict):
        members = [f"{text(k)}{gap()}:{gap()}{respell(v, rng)}" for k, v in value.items()]
        rng.shuffle(members)
        body = f"{{{gap()}{f'{gap()},{gap()}'.join(members)}{gap()}}}"
    elif isinstance(value, list):
        items = [respell(v, rng) for v in value]
        body = f"[{gap()}{f'{gap()},{gap()}'.join(items)}{gap()}]"
    elif isinstance(value, str):
        body = text(value)
    elif value is None or isinstance(value, bool):
        body = json.dumps(value)
    else:
        body = rng.choice([dumps(value), f"{value:.3f}", f"{value:e}", f"{value * 10}E-1"])
        try:
            body = body if json.loads(body) == value else dumps(value)
        except ValueError:  # 1e+20E-1
            body = dumps(value)
    return gap() + body + gap()


def pieces(text: str, rng: random.Random):
    while text:
        n = rng.randint(1, 12)
        yield text[:n]
        text = text[n:]


@pytest.mark.parametrize("seed", range(6))
def test_agrees_with_the_reference_on_any_spelling(seed):
    rng = random.Random(seed)
    good = bad = 0
    while good + bad < 700:
        schema = random_schema(rng)
        try:
            grammar = Grammar.from_schema(schema, whitespace=0, property_order="any")
        except (SchemaError, UnsupportedError):
            continue
        reference = Draft202012Validator(schema)
        values = [random_value(rng) for _ in range(8)]
        values += [json.loads(random_output(grammar, rng)) for _ in range(4)]
        for value in values:
            if re.search(f"{BEYOND_REFERENCE.pattern}|Infinity|[0-9]e", json.dumps(value)):
                continue
            text = respell(value, rng)
            reader = Reader(grammar)
            valid = reference.is_valid(value)
            try:
                for piece in pieces(text, rng):
                    reader.feed(piece)
                assert reader.finish() == value and valid, f"{text}: {schema}"
                good += 1
            except (ViolationError, TruncatedError) as error:
                assert not valid, f"{text}: {error}: {schema}"
                bad += 1
                if not isinstance(error, ViolationError):
                    continue
                # Until just before the mistake there was a valid way to go on.
                before = Reader(grammar)
                before.feed(reader.text[:-1])
                partial = before.partial()
                assert partial is not None and reference.is_valid(partial.value), text
    assert good > 150 and bad > 150


@pytest.mark.parametrize("seed", range(4))
def test_a_reply_cut_anywhere_can_be_completed(seed):
    rng = random.Random(seed)
    grammar = Grammar.from_schema(PERSON, whitespace=0, property_order="any")
    reference = Draft202012Validator(PERSON)
    for _ in range(40):
        value = json.loads(random_output(grammar, rng))
        text = respell(value, rng)
        reader = Reader(grammar)
        reader.feed(text[: rng.randrange(len(text))])
        partial = reader.partial()
        assert reference.is_valid(partial.value)
        for name, there in partial.value.items():  # what is not marked is what was written
            if not any(place.startswith(f"$.{name}") for place in partial.unfinished):
                assert there == value[name], (text, partial)
        reader.feed(text[len(reader.text) :])  # looking does not disturb the reader
        assert reader.finish() == value


@pytest.mark.parametrize(
    ("text", "path", "problem", "example"),
    [
        ('{"name":"abcdefghi', "$.name", '"i" is not allowed here', '"'),
        ('{"age":-5,', "$.age", "-5 is not allowed here", "0"),
        ('{"age":1 2', "$.age", "'2' after a complete value is not allowed here", ',"name":""'),
        ('{"name":"a","age":tru e', "$.age", '"tru" is not allowed here', "0"),
        ('{"name":"a"}', "$", "'}' is not allowed here", ',"age":0'),
        ("Here is", "$", '"Here" is not allowed here', None),
        ('{"color"', "$", '"c" is not allowed here', 'name":""'),
        ('{"age":3,"age"', "$", '"a" is not allowed here', 'name":""'),
        ('{"tags":["a",5]', "$.tags[1]", "5 is not allowed here", '""'),
        ('{"tags":["a"]]', "$", "']' is not allowed here", ',"name":""'),
        ('{"name":"a","age":1,"tags":[],"ok":true} x', "$", '"x" is not allowed here', None),
        ('{"name":"\\q', "$.name", "the escape '\\\\q' is not allowed here", '"'),
        ('{"name":"\\ud800x', "$.name", "the escape '\\\\ud800x' is not allowed here", '"'),
        ('{"name":"a\nb', "$.name", "a control character inside a text is not allowed here", '"'),
        ('{"age":01,', "$.age", '"01" is not allowed here', "0"),
        ('{"age":1e9999,', "$.age", "1e9999 is out of range", None),
    ],
)
def test_says_what_is_wrong_and_where(text, path, problem, example):
    reader = reader_for(PERSON)
    with pytest.raises(ViolationError) as caught:
        reader.feed(text)
    error = caught.value
    assert (error.path, error.problem) == (path, problem)
    if example is not None:
        assert error.example == example


def test_reports_what_the_model_did_not_write():
    reader = reader_for(PERSON)
    reader.feed('{"name": "Ada", "tags": ["x", "y')
    partial = reader.partial()
    assert partial.value == {"name": "Ada", "tags": ["x", "y"], "age": 0, "ok": True}
    assert set(partial.unfinished) == {"$.tags[1]", "$.tags", "$.age", "$.ok"}
    with pytest.raises(TruncatedError) as caught:
        reader.finish()
    assert caught.value.partial == partial


def test_a_number_ends_with_the_reply():
    reader = reader_for({"type": "integer", "minimum": 10})
    reader.feed("1")
    reader.feed("2")  # on its own, neither piece says whether the number is valid
    assert reader.finish() == 12
    late = reader_for({"type": "integer", "minimum": 10})
    late.feed("7")
    with pytest.raises(ViolationError, match="7 is not allowed here"):
        late.finish()
