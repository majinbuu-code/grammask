import json
import random

import pytest
from jsonschema import Draft202012Validator
from test_schema import TREE

from grammask import Grammar, Matcher, RejectedError, Vocab
from grammask.cli import main

BYTES = Vocab([bytes([b]) for b in range(256)] + [None], eos=256)
PERSON = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1},
        "age": {"type": "integer", "minimum": 0},
    },
    "required": ["name", "age"],
    "additionalProperties": False,
}


def test_forced_bytes():
    m = Matcher(Grammar.from_schema(PERSON, whitespace=0), BYTES)
    assert m.forced() == b'{"name":"'
    m.accept_bytes(m.forced() + b'Ada"')
    assert m.forced() == b',"age":'
    m.accept_bytes(m.forced())
    assert m.forced() == b""  # any digit will do


def test_end_of_sequence_only_when_complete():
    m = Matcher(Grammar.from_schema({"type": "integer"}), BYTES)
    assert not m.is_allowed(256)
    with pytest.raises(RejectedError):
        m.accept(256)
    m.accept(ord("7"))
    assert m.complete and m.is_allowed(256)
    m.accept(256)
    assert m.finished and m.mask() == 0
    with pytest.raises(RejectedError):
        m.accept(ord("7"))


def test_rejection_changes_nothing():
    m = Matcher(Grammar.from_schema(PERSON), BYTES)
    before = m.state
    with pytest.raises(RejectedError):
        m.accept_bytes(b'{"nope')
    assert m.state is before


def test_forks_are_independent():
    m = Matcher(Grammar.from_choices(["cat", "car"]), BYTES)
    m.accept_bytes(b"ca")
    other = m.fork()
    m.accept(ord("t"))
    assert m.complete and not other.complete
    assert other.allowed() == sorted(b"rt")
    m.reset()
    assert m.state is m.grammar.start


def test_shortest_completion():
    grammar = Grammar.from_schema(PERSON, whitespace=0)
    m = Matcher(grammar, BYTES)
    assert m.completion() == b'{"name":"0","age":0}'
    m.accept_bytes('{"name":"名'.encode()[:-1])  # stopped inside a character
    text = b'{"name":"' + "名".encode()[:-1] + m.completion()
    assert Draft202012Validator(PERSON).is_valid(json.loads(text))


@pytest.mark.parametrize("schema", [PERSON, TREE, {"type": "array", "minItems": 5000}])
def test_token_budget_is_never_exceeded(schema):
    rng = random.Random(5)
    grammar = Grammar.from_schema(schema, whitespace=0)
    budget = len(grammar.shortest()) + 40
    for _ in range(3):
        m, out = Matcher(grammar, BYTES), b""
        for left in reversed(range(budget)):
            token = rng.choice(m.allowed())
            if not m.fits(token, left) or token == 256:
                break
            m.accept(token)
            out += bytes([token])
        out += m.completion()
        assert len(out) <= budget
        assert Draft202012Validator(schema).is_valid(json.loads(out))


def test_shortest_is_shortest():
    """Compared with breadth-first search over all outputs."""
    grammar = Grammar.from_schema(
        {"type": "array", "items": {"enum": [10, 2, "x"]}, "minItems": 2}, whitespace=1
    )
    layer, length = {grammar.start}, 0
    while not any(map(grammar.nullable, layer)):
        layer = {grammar.step(s, b) for s in layer for b in grammar.first_bytes(s)}
        length += 1
    assert len(grammar.shortest()) == length


def test_command_line(tmp_path, capsys):
    schema, document = tmp_path / "schema.json", tmp_path / "doc.json"
    schema.write_text(json.dumps(PERSON))
    document.write_text('{"name": "Ada", "age": 36}\n')
    assert main(["check", str(schema)]) == 0
    assert main(["test", str(schema), str(document)]) == 0
    capsys.readouterr()
    assert main(["sample", str(schema), "-n", "20", "--seed", "1"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 20
    assert all(Draft202012Validator(PERSON).is_valid(json.loads(line)) for line in lines)
    schema.write_text('{"uniqueItems": true}')
    assert main(["check", str(schema)]) == 2
    assert "uniqueItems" in capsys.readouterr().err
