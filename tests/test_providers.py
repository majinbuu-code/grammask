"""Schemas prepared for OpenAI and Anthropic."""

import importlib.util
import json
import os
import random

import pytest
from helpers import random_output
from jsonschema import Draft202012Validator
from provider_rules import problems
from test_schema_fuzz import BEYOND_REFERENCE, random_schema

from grammask import (
    Grammar,
    RejectedError,
    SchemaError,
    UnsupportedError,
    ViolationError,
    counterexample,
    fit,
)
from grammask.cli import main

PROVIDERS = ("openai", "anthropic")


def essence(node):
    """A schema without its patterns, its descriptions and types that an enum implies."""
    if isinstance(node, list):
        return [essence(child) for child in node]
    if not isinstance(node, dict):
        return node
    if "enum" in node and "properties" not in node:
        return {"enum": node["enum"]}
    return {k: essence(v) for k, v in node.items() if k not in ("pattern", "description")}


def official_checks(schema: dict, provider: str) -> list:
    """What the companies' own code says about a schema, where it is at hand."""
    if provider == "anthropic":
        if importlib.util.find_spec("anthropic") is None:
            return []
        from anthropic import transform_schema

        # The SDK rewrites what the API would refuse.  There must be nothing to do,
        # except that it also moves patterns to the description, and the API takes them.
        return [] if essence(transform_schema(schema)) == essence(schema) else [schema]
    path = os.environ.get("OPENAI_SCHEMA_LINT")  # check_job_inputs.py of openai-python
    if not path:
        return []
    spec = importlib.util.spec_from_file_location("openai_lint", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.lint_schema(schema)


TREE = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "kids": {"type": "array", "items": {"$ref": "#/$defs/Tree"}},
    },
    "required": ["name", "kids"],
}
CHAIN = {
    "type": "object",
    "properties": {"value": {"type": "integer", "minimum": 0}, "next": {"$ref": "#/$defs/Chain"}},
}


def everyday_schema(rng: random.Random, depth: int = 3):
    """The kind of schema people write: typed, with all the features they use."""
    leaves = [
        lambda: {"type": "string"},
        lambda: {
            "type": "string",
            "minLength": rng.randint(0, 2),
            "maxLength": rng.randint(2, 200),
        },
        lambda: {
            "type": "string",
            "pattern": rng.choice(["^(?:a|b)+$", "^(?=.*x)", r"^\d{3}-\w*$"]),
        },
        lambda: {"type": "string", "format": rng.choice(["date", "uuid", "uri", "email", "phone"])},
        lambda: {"type": "integer", "minimum": rng.randint(-3, 1), "maximum": rng.randint(2, 90)},
        lambda: {"type": "number", "exclusiveMinimum": 0},
        lambda: {"type": "integer", "multipleOf": rng.randint(2, 7)},
        lambda: {"type": rng.choice(["boolean", "null", "number", ["string", "null"]])},
        lambda: {"enum": rng.sample(["a", "b", "名", 1, 2.5, True, None], 3)},
        lambda: {"const": rng.choice(["a", 7])},
        lambda: {"$ref": rng.choice(["#/$defs/Tree", "#/$defs/Chain", "#/$defs/Level"])},
    ]

    def some_object(**extra):
        names = rng.sample(["id", "name", "tags", "the end"], rng.randint(1, 3))
        body = {"type": "object", "properties": {n: sub() for n in names}, **extra}
        return body | {"required": rng.sample(names, rng.randint(0, len(names)))}

    def tagged(tag):
        body = some_object()
        body["properties"]["kind"] = {"const": tag}
        return body | {"required": [*body["required"], "kind"]}

    def sub():
        return everyday_schema(rng, depth - 1)

    branches = [
        some_object,
        some_object,
        lambda: some_object(additionalProperties=False),
        lambda: some_object(minProperties=rng.randint(0, 1)),
        lambda: {"type": "object", "additionalProperties": sub()},
        lambda: {
            "type": "object",
            "additionalProperties": sub(),
            "minProperties": 1,
            "maxProperties": 3,
        },
        lambda: {"type": "array", "items": sub(), "minItems": rng.randint(0, 3)},
        lambda: {"type": "array", "items": sub(), "maxItems": rng.randint(0, 3)},
        lambda: {"type": "array", "items": {"type": "integer"}, "uniqueItems": True},
        lambda: {"type": "array", "prefixItems": [sub(), sub()], "minItems": 2, "maxItems": 2},
        lambda: {"anyOf": [sub(), {"type": "null"}]},
        lambda: {"oneOf": [tagged("a"), tagged("b")]},
        lambda: {"allOf": [some_object(), some_object()]},
        lambda: {"description": "About this.", **sub()},
    ]
    schema = rng.choice(branches if depth and rng.random() < 0.8 else leaves)()
    if depth == 3:
        level = {"type": "string", "enum": ["low", "high"]}
        schema = {**schema, "$defs": {"Tree": TREE, "Chain": CHAIN, "Level": level}}
    return schema


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("seed", range(6))
def test_random_schemas(provider, seed):
    """Whatever is sent is accepted, loses nothing valid, and comes back valid."""
    rng = random.Random(seed)
    fitted = accepted = caught = 0
    for i in range(160):
        document = everyday_schema(rng) if i % 2 else random_schema(rng)
        if not isinstance(document, dict):
            continue
        try:
            fitting = fit(document, provider)
        except (UnsupportedError, SchemaError):
            continue
        fitted += 1
        about = f"{document} became {fitting.schema}"
        assert not problems(fitting.schema, provider), about
        assert not official_checks(fitting.schema, provider), about
        assert counterexample(fitting.target, fitting.schema) is None, about
        gap = fitting.counterexample()
        assert (gap is None) == (not fitting.losses), about
        reference = Draft202012Validator(document)
        sent = Grammar.from_schema(fitting.schema, property_order="any")
        for text in [random_output(sent, rng) for _ in range(6)] + ([gap] if gap else []):
            try:
                value = fitting.read(text)
            except RejectedError as error:
                if "out of range" in str(error):  # 1e9999, which a float cannot hold
                    continue
                assert gap or fitting.late, f"{text}: {about}"
                caught += 1
                continue
            assert text != gap, about
            accepted += 1
            if not BEYOND_REFERENCE.search(json.dumps(value)):
                assert reference.is_valid(value), f"{text} gave {value}: {about}"
    assert fitted > 60 and accepted > 250, (fitted, accepted, caught)


def test_optional_properties_become_nullable_for_openai():
    document = {
        "type": "object",
        "properties": {"a": {"type": "string"}, "b": {"type": ["string", "null"]}},
    }
    fitting = fit(document, "openai")
    assert fitting.schema["required"] == ["a", "b"]
    assert fitting.schema["properties"]["a"]["type"] == ["string", "null"]
    # A null that the document does not allow means "left out"; one that it allows stays.
    assert fitting.read({"a": None, "b": None}) == {"b": None}
    assert fit(document, "anthropic").schema["required"] == []


@pytest.mark.parametrize("provider", PROVIDERS)
def test_what_neither_api_can_return_comes_back_in_its_own_form(provider):
    document = {
        "type": "object",
        "properties": {
            "prices": {"type": "object", "additionalProperties": {"type": "number"}},
            "point": {
                "type": "array",
                "prefixItems": [{"type": "number"}, {"type": "string"}],
                "minItems": 2,
                "maxItems": 2,
            },
        },
        "required": ["prices", "point"],
    }
    fitting = fit(document, provider)
    prices = [{"key": "tea", "value": 3}, {"key": "名", "value": 1.5}]
    reply = {"prices": prices, "point": {"item_0": 1, "item_1": "x"}}
    assert fitting.read(reply) == {"prices": {"tea": 3, "名": 1.5}, "point": [1, "x"]}
    with pytest.raises(ViolationError, match=r"\$\.prices: a key occurs twice"):
        fitting.read({**reply, "prices": [prices[0], prices[0]]})


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_root_that_is_not_an_object_is_wrapped(provider):
    fitting = fit({"type": "array", "items": {"type": "integer"}}, provider)
    assert fitting.schema["type"] == "object"
    assert fitting.read('{"value": [1, 2]}') == [1, 2]


def test_recursion():
    document = {**TREE, "$defs": {"Tree": TREE}}
    assert fit(document, "openai").exact
    fitting = fit(document, "anthropic", depth=2)
    assert "nesting stops at 2 levels" in fitting.notes[0]
    leaf = {"name": "c", "kids": None}
    reply = {"name": "a", "kids": [{"name": "b", "kids": [leaf]}]}
    assert fitting.read(reply)["kids"][0]["kids"] == [{"name": "c", "kids": []}]
    endless = {"type": "object", "properties": {"x": {"$ref": "#"}}, "required": ["x"]}
    with pytest.raises((UnsupportedError, SchemaError)):
        fit(endless, "anthropic")


def test_losses_come_with_an_example():
    document = {
        "type": "object",
        "properties": {
            "age": {"type": "integer", "minimum": 0, "maximum": 120},
            "stars": {"type": "integer", "minimum": 1, "maximum": 5},
            "code": {"type": "string", "pattern": "^(?:a|b){2}$"},
            "note": {"type": "string", "maxLength": 9},
        },
        "required": ["age", "stars", "code", "note"],
    }
    assert fit(document, "openai").exact
    fitting = fit(document, "anthropic")
    sent = fitting.schema["properties"]
    assert sent["stars"] == {"type": "integer", "enum": [1, 2, 3, 4, 5]}
    assert sent["code"]["pattern"] == "^(a|b){2}$"
    assert sent["note"]["pattern"] == r"^(.|\s){0,9}$"
    assert sent["age"] == {"type": "integer", "description": "{minimum: 0, maximum: 120}"}
    (loss,) = fitting.losses  # everything but the age is enforced all the same
    assert (loss.path, loss.example) == ("$.age", "-1")
    assert '"age":-1' in fitting.counterexample()
    assert not fitting.exact


def test_unions():
    def shape(kind, **props):
        return {
            "type": "object",
            "properties": {"kind": {"const": kind}, **props},
            "required": ["kind", *props],
            "additionalProperties": False,
        }

    document = {
        "oneOf": [shape("dot"), shape("circle", r={"type": "number"})],
        "discriminator": {"propertyName": "kind"},
    }
    for provider in PROVIDERS:
        fitting = fit(document, provider)
        assert fitting.exact
        assert "oneOf" not in json.dumps(fitting.schema)
        assert fitting.read({"value": {"kind": "circle", "r": 2}}) == {"kind": "circle", "r": 2}


def test_rules_for_the_finished_value():
    fitting = fit({"type": "array", "items": {"type": "integer"}, "uniqueItems": True}, "openai")
    assert fitting.counterexample() is None and not fitting.exact
    assert fitting.late == ["$: uniqueItems"]
    with pytest.raises(ViolationError, match="unique"):
        fitting.read({"value": [1, 2, 1.0]})


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize(
    ("document", "problem"),
    [
        ({}, "accepts any JSON value"),
        ({"type": "object", "properties": {"x": {}}, "required": ["x"]}, r"\$\.x accepts any"),
        ({"type": "array", "prefixItems": [{"type": "null"}]}, "fixed length"),
        ({"type": "array", "items": {"type": "null"}, "contains": {}}, "contains"),
        ({"type": "integer", "minimum": 3, "maximum": 2}, "satisf|impossible"),
    ],
)
def test_refuses_what_it_cannot_express(provider, document, problem):
    with pytest.raises((UnsupportedError, SchemaError), match=problem):
        fit(document, provider)


def test_the_size_limits_of_openai():
    deep: dict = {"type": "string"}
    for _ in range(11):
        deep = {"type": "object", "properties": {"x": deep}, "required": ["x"]}
    with pytest.raises(UnsupportedError, match="10 levels"):
        fit(deep, "openai")
    fit(deep, "anthropic")
    words = {"type": "string", "enum": [f"w{i}" for i in range(1001)]}
    with pytest.raises(UnsupportedError, match="1000 enum values"):
        fit({"type": "object", "properties": {"x": words}}, "openai")


def test_descriptions_survive():
    document = {
        "type": "object",
        "description": "A person.",
        "properties": {
            "home": {"$ref": "#/$defs/City", "description": "Where they live."},
            "age": {"type": "integer", "minimum": 0, "description": "In years.", "default": 1},
        },
        "required": ["home", "age"],
        "$defs": {"City": {"type": "string", "description": "A city."}},
    }
    for provider in PROVIDERS:
        sent = fit(document, provider).schema
        assert sent["description"] == "A person."
        assert sent["properties"]["home"]["description"] == "Where they live."
        assert sent["$defs"]["City"]["description"] == "A city."
        assert "In years." in sent["properties"]["age"]["description"]
        assert "default: 1" in sent["properties"]["age"]["description"]


def test_pydantic_models():
    pydantic = pytest.importorskip("pydantic")

    class Item(pydantic.BaseModel):
        name: str = pydantic.Field(max_length=20)
        price: float = pydantic.Field(gt=0)
        size: tuple[int, int] | None = None

    class Order(pydantic.BaseModel):
        items: list[Item]
        notes: dict[str, str] = {}

    reply = {
        "items": [{"name": "tea", "price": 2.5, "size": {"item_0": 1, "item_1": 2}}],
        "notes": [{"key": "a", "value": "b"}],
    }
    for provider in PROVIDERS:
        order = Order.model_validate(fit(Order, provider).read(reply))
        assert order.items[0].size == (1, 2)
        assert order.notes == {"a": "b"}


def test_command_line(tmp_path, capsys):
    narrow, wide = tmp_path / "narrow.json", tmp_path / "wide.json"
    narrow.write_text('{"type": "integer", "minimum": 0, "maximum": 200}')
    wide.write_text('{"type": "integer", "minimum": -5, "maximum": 100}')
    assert main(["fit", str(narrow), "--for", "anthropic"]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["properties"]["value"]["type"] == "integer"
    assert "$: minimum 0, maximum 200 is not enforced, so -1 can come back" in err
    assert main(["fit", str(narrow), "--for", "openai"]) == 0
    assert "proved" in capsys.readouterr().err
    assert main(["diff", str(narrow), str(wide)]) == 1
    assert capsys.readouterr().out == "101\n"
    assert main(["diff", str(wide), str(wide)]) == 0
    assert "proved" in capsys.readouterr().out
