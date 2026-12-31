"""Behaviour worth naming, beyond what the random tests establish."""

import json

import pytest

from grammask import Grammar, SchemaError, UnsupportedError


def accepts(schema, text: str, **options) -> bool:
    return Grammar.from_schema(schema, **options).matches(text)


TREE = {
    "$defs": {
        "node": {
            "type": "object",
            "properties": {
                "value": {"type": "integer"},
                "children": {"type": "array", "items": {"$ref": "#/$defs/node"}},
            },
            "required": ["value"],
            "additionalProperties": False,
        }
    },
    "$ref": "#/$defs/node",
}


def test_recursion():
    text = '{"value": 0}'
    for _ in range(200):
        text = '{"value": 1, "children": [' + text + "]}"
    assert accepts(TREE, text)
    assert not accepts(TREE, text[:-1])


def test_all_of_intersects_the_parts():
    schema = {
        "allOf": [
            {"properties": {"n": {"type": "integer", "minimum": 10}}},
            {"properties": {"n": {"maximum": 12, "multipleOf": 4}}, "required": ["n"]},
        ],
        "type": "object",
        "additionalProperties": True,
    }
    assert [n for n in range(30) if accepts(schema, json.dumps({"n": n}))] == [12]


def test_discriminated_union():
    schema = {
        "oneOf": [
            {
                "type": "object",
                "properties": {"kind": {"const": kind}, "size": {"type": kind}},
                "required": ["kind", "size"],
            }
            for kind in ("string", "number")
        ]
    }
    assert accepts(schema, '{"kind": "number", "size": 3}')
    assert not accepts(schema, '{"kind": "number", "size": "3"}')


def test_additional_names_exclude_declared_ones():
    schema = {
        "type": "object",
        "properties": {"id": {"type": "integer"}},
        "additionalProperties": {"type": "string"},
    }
    assert accepts(schema, '{"id": 1, "other": "x"}')
    assert not accepts(schema, '{"id": "x"}')
    assert not accepts(schema, r'{"\u0069d": "x"}')  # the same name, escaped


def test_property_order():
    schema = {"properties": {"a": True, "b": True}, "type": "object"}
    assert accepts(schema, '{"a": 1, "b": 2}')
    assert not accepts(schema, '{"b": 2, "a": 1}')
    assert accepts(schema, '{"b": 2, "a": 1}', property_order="any")


def test_whitespace():
    assert accepts({"type": "array"}, "[\n    1,\n    2\n]")
    assert accepts({"type": "array"}, "[1,2]", whitespace=0)
    assert not accepts({"type": "array"}, "[1, 2]", whitespace=0)


def test_schema_text_keeps_exact_decimals():
    schema = '{"type": "number", "minimum": 0.12345678901234567890}'
    assert accepts(schema, "0.1234567890123456789")
    assert not accepts(schema, "0.1234567890123456788")


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "array", "uniqueItems": True},
        {"type": "array", "contains": {"type": "string"}},
        {"type": "string", "format": "uri"},
        {"type": "string", "pattern": r"\bword\b"},
        {"$ref": "https://example.com/other.json"},
        {"type": "object", "minProperties": 3},
        # Found while compiling, although no output may ever get that deep.
        {"items": {"properties": {"x": {"items": {"uniqueItems": True}}}}},
    ],
)
def test_refuses_instead_of_ignoring(schema):
    with pytest.raises(UnsupportedError):
        Grammar.from_schema(schema)


@pytest.mark.parametrize(
    "schema",
    [
        False,
        {"type": "string", "minLength": 3, "maxLength": 2},
        {"type": "integer", "minimum": 11, "maximum": 14, "multipleOf": 5},
        {"type": "string", "pattern": "^a+$", "enum": ["b"]},
        {"type": "object", "properties": {"x": {"$ref": "#"}}, "required": ["x"]},
        {"$ref": "#"},
        {"$ref": "#/$defs/missing"},
        {"type": "text"},
    ],
)
def test_reports_schemas_nothing_can_satisfy(schema):
    with pytest.raises(SchemaError):
        Grammar.from_schema(schema)


def test_unsatisfiable_branches_are_never_entered():
    schema = {
        "type": "object",
        "properties": {
            "loop": {"type": "object", "properties": {"x": {"$ref": "#/properties/loop"}},
                     "required": ["x"]},
            "ok": {"type": "null"},
        },
        "additionalProperties": False,
    }  # fmt: skip
    grammar = Grammar.from_schema(schema, whitespace=0)
    state = grammar.start
    for byte in b'{"':
        state = grammar.step(state, byte)
    assert grammar.first_bytes(state) == b"o"  # "loop" could never be finished


def test_regex_and_choices():
    version = Grammar.from_regex(r"v\d+(\.\d+){2}")
    assert version.matches("v1.20.3") and not version.matches("v1.2")
    label = Grammar.from_choices(["positive", "negative", "中立"])
    assert label.matches("中立") and not label.matches("neutral")
