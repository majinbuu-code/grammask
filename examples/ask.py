"""Ask OpenAI or Claude for a record that fits a schema.  This makes real, paid requests.

    pip install openai anthropic
    python examples/ask.py openai "Ada Lovelace, 36, mathematician"
    python examples/ask.py anthropic "Ada Lovelace, 36, mathematician"

OpenAI needs OPENAI_API_KEY.  Claude needs `ant auth login` or ANTHROPIC_API_KEY.
"""

import json
import sys

from grammask import RefusedError, TruncatedError, ViolationError, fit

PERSON = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1, "maxLength": 60},
        "age": {"type": "integer", "minimum": 0, "maximum": 120},
        "skills": {  # a map with free keys, which neither API can return as such
            "type": "object",
            "description": "Level from 1 to 5 for every skill you can infer.",
            "additionalProperties": {"type": "integer", "minimum": 1, "maximum": 5},
        },
        "website": {"type": "string", "format": "uri"},
    },
    "required": ["name", "age", "skills"],
}


def ask(provider: str, text: str):
    person = fit(PERSON, provider)
    if provider == "openai":
        from openai import OpenAI

        return person.ask(OpenAI(), model="gpt-6.3-astra", input=text)

    from anthropic import Anthropic

    return person.ask(
        Anthropic(),
        model="claude-opus-5-6",
        max_tokens=16_000,
        messages=[{"role": "user", "content": text}],
        # Lets another Claude model answer if a safety check declines the request.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("openai", "anthropic"):
        sys.exit(__doc__)
    try:
        reply = ask(sys.argv[1], f"Describe this person: {sys.argv[2]}")
    except RefusedError as error:
        sys.exit(f"refused: {error}")
    except TruncatedError as error:
        sys.exit(f"{error}; so far: {error.partial}")
    except ViolationError as error:
        sys.exit(f"no attempt fits the schema: {error}")
    print(json.dumps(reply.value, ensure_ascii=False, indent=2))
    for problem in reply.problems:
        print(f"discarded an earlier reply: {problem}", file=sys.stderr)
