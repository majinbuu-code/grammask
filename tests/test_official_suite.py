"""The official JSON-Schema-Test-Suite, as an exact equivalence test.

For every schema that compiles, a document must be accepted if and only if the
suite calls it valid.  Fetch the suite once with:

    git clone https://github.com/json-schema-org/JSON-Schema-Test-Suite \
        tests/JSON-Schema-Test-Suite
"""

import json
from decimal import Decimal
from pathlib import Path

import pytest
from helpers import dumps

from grammask import Grammar, SchemaError, UnsupportedError

ROOT = Path(__file__).parent / "JSON-Schema-Test-Suite" / "validation" / "tests"
FILES = sorted([*ROOT.glob("*.json"), *ROOT.glob("optional/*.json")])
DRAFT = 2020

pytestmark = pytest.mark.skipif(not FILES, reason="official suite not cloned")

# Valid strings that no format accepts here, on purpose (see formats.py).
NARROW_FORMATS = {
    "format-date-time.json": ("leap second", "case-insensitive"),
    "format-time.json": ("leap second", "case-insensitive"),
    "format-email.json": ("quoted", "address-literal", "in the local part", "address literal"),
    "format-hostname.json": ("Punycode", "KERAIA", "GERESH", "GERSHAYIM", "KATAKANA", "Arabic",
                             "ZERO WIDTH", "MIDDLE DOT", "A-label"),
}  # fmt: skip


def applies(compatibility: str | None) -> bool:
    """Implements the suite's version markers, such as "6,<=2019" or "=3,7"."""
    if compatibility is None:
        return True
    since = None
    for part in compatibility.split(","):
        if part.startswith("<="):
            if (since or 0) <= DRAFT <= int(part[2:]):
                return True
            since = None
        elif part.startswith("="):
            if int(part[1:]) == DRAFT:
                return True
        else:
            since = int(part)
    return since is not None and since <= DRAFT


def cases(path: Path):
    for case in json.loads(path.read_text(), parse_float=Decimal)["tests"]:
        # `format` may be a mere annotation; this engine always enforces it.
        annotation = "format-annotation" in case.get("tags", ())
        if applies(case.get("compatibility")) and not annotation:
            yield case


def check(path: Path) -> tuple[int, int, list[str]]:
    """Returns (correct, refused, mismatches)."""
    correct = refused = 0
    wrong = []
    for case in cases(path):
        try:
            grammar = Grammar.from_schema(case["schema"], property_order="any")
        except UnsupportedError:
            refused += len(case["tests"])
            continue
        except SchemaError as error:
            assert "no JSON value" in str(error), (case["description"], error)
            grammar = None  # correct if every document in the case is invalid
        for test in case["tests"]:
            name = f"{case['description']} / {test['description']}"
            if "only an annotation by default" in name:
                continue
            text = dumps(test["data"]).encode("utf-8", "surrogatepass")
            accepted = grammar is not None and grammar.matches(text)
            if accepted == test["valid"]:
                correct += 1
            elif accepted:
                wrong.append(f"ACCEPTED INVALID {name}: {text.decode()}")
            elif not any(hint in name for hint in NARROW_FORMATS.get(path.name, ())):
                wrong.append(f"rejected valid {name}: {text.decode()}")
    return correct, refused, wrong


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_agrees_with_the_suite(path):
    _, _, wrong = check(path)
    assert not wrong, "\n".join(wrong)


if __name__ == "__main__":
    results = [check(path) for path in FILES]
    print("correct:", sum(r[0] for r in results))
    print("refused:", sum(r[1] for r in results))
    print("wrong:  ", sum(len(r[2]) for r in results))
    print("\n".join(line for r in results for line in r[2]))
