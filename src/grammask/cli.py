"""``grammask`` on the command line: fit, compare, check, sample and test schemas."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from .compare import counterexample
from .errors import GrammaskError
from .grammar import Grammar
from .providers import PROVIDERS, Fit, fit


def sample(grammar: Grammar, rng: random.Random, budget: int = 200) -> str:
    """A random valid output of roughly at most ``budget`` bytes.

    Stands in for a model that knows nothing: every byte is chosen blindly among
    the allowed ones, so whatever comes out is the grammar's doing.
    """
    state, out = grammar.start, bytearray()
    while len(out) < budget:
        options = grammar.first_bytes(state)
        if grammar.nullable(state) and (not options or rng.random() < 0.3):
            return out.decode()
        # Prefer readable characters, and close strings before they get long.
        readable = bytes(b for b in options if chr(b).isalnum() and b < 0x80)
        structural = bytes(b for b in options if b in b'"}],:')
        pool = structural if structural and rng.random() < 0.25 else readable or options
        byte = rng.choice(pool)
        state = grammar.step(state, byte)
        out.append(byte)
    return (out + grammar.shortest(state)).decode()


def report(fitting: Fit) -> str:
    """What a schema loses on the way to a provider."""
    lines = [str(loss) for loss in fitting.losses]
    lines += [f"{rule} (checked once the reply is complete)" for rule in fitting.late]
    lines += [f"note: {note}" for note in fitting.notes]
    gap = fitting.counterexample()
    if gap is not None:
        lines.append(f"{fitting.provider.name} accepts this, your schema does not: {gap}")
    elif not fitting.late:
        lines.append(f"proved: whatever {fitting.provider.name} lets through fits your schema")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="grammask", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    adapt = commands.add_parser("fit", help="rewrite a schema for OpenAI or Anthropic")
    adapt.add_argument("--for", dest="provider", choices=PROVIDERS, required=True)
    adapt.add_argument("--depth", type=int, default=3, help="levels of recursion (default: 3)")
    diff = commands.add_parser("diff", help="find a document that fits one schema, not the other")
    check = commands.add_parser("check", help="can this schema be enforced exactly?")
    make = commands.add_parser("sample", help="print random documents that fit a schema")
    test = commands.add_parser("test", help="is a document something the schema can generate?")
    for command in (adapt, diff, check, make, test):
        command.add_argument("schema", type=Path, help="JSON Schema file")
    diff.add_argument("other", type=Path, help="JSON Schema file that should allow as much")
    make.add_argument("-n", type=int, default=3, help="how many (default: 3)")
    make.add_argument("--seed", type=int, help="make the output repeatable")
    test.add_argument("document", type=Path, help="JSON file, tested byte for byte")
    args = parser.parse_args(argv)

    try:
        schema = args.schema.read_text("utf-8")
        if args.command == "fit":
            fitting = fit(schema, args.provider, depth=args.depth)
            print(report(fitting), file=sys.stderr)
            print(json.dumps(fitting.schema, ensure_ascii=False, indent=2))
            return 0
        if args.command == "diff":
            found = counterexample(schema, args.other.read_text("utf-8"))
            print("proved: there is none" if found is None else found)
            return 0 if found is None else 1
        whitespace = 0 if args.command == "sample" else 16
        grammar = Grammar.from_schema(schema, whitespace=whitespace)
    except (GrammaskError, json.JSONDecodeError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 2
    except OSError as error:
        print(error, file=sys.stderr)
        return 2

    if args.command == "check":
        print("ok, enforced exactly; shortest document:", grammar.shortest().decode())
    elif args.command == "sample":
        rng = random.Random(args.seed)
        for _ in range(args.n):
            print(sample(grammar, rng))
    else:
        accepted = grammar.matches(args.document.read_bytes().strip())
        print("accepted" if accepted else "rejected")
        return 0 if accepted else 1
    return 0
