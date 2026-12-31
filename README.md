# grammask

[![CI](https://github.com/majinbuu-code/grammask/actions/workflows/ci.yml/badge.svg)](https://github.com/majinbuu-code/grammask/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**English** | [中文](README.zh-CN.md)

JSON Schema for language models, enforced and proved. In pure Python, with no dependencies.

- **OpenAI and Claude** enforce a schema on their servers, but each accepts only part of JSON
  Schema and enforces less than it accepts. grammask rewrites your schema for either one, tells you
  exactly which rules get lost, and checks the reply against all of them while it streams in.
- **Local models**: grammask is the constraint engine itself. At every step it says which tokens may
  come next, so nothing invalid can be generated.

Both rest on the same engine, which can decide questions such as "is there any document that this
schema allows and that one does not?".

## OpenAI and Claude

```bash
pip install git+https://github.com/majinbuu-code/grammask
```

```python
from grammask import fit

movie = {
    "type": "object",
    "properties": {
        "title": {"type": "string", "maxLength": 80},
        "year": {"type": "integer", "minimum": 1888, "maximum": 2100},
        "stars": {"type": "integer", "minimum": 1, "maximum": 5},
        "cast": {"type": "object", "additionalProperties": {"type": "string"}},
        "trailer": {"type": "string", "format": "uri"},
    },
    "required": ["title", "year", "stars", "cast"],
}
```

With OpenAI's SDK:

```python
from openai import OpenAI

reply = fit(movie, "openai").ask(OpenAI(), model="gpt-6.3-astra", input="Describe Alien.")
reply.value       # {"title": "Alien", "year": 1979, ..., "cast": {"Ripley": "Sigourney Weaver"}}
```

With Anthropic's:

```python
from anthropic import Anthropic

reply = fit(movie, "anthropic").ask(
    Anthropic(),
    model="claude-opus-5-6",      # needs 30-day data retention; claude-opus-5-5 does not
    max_tokens=16_000,
    messages=[{"role": "user", "content": "Describe Alien."}],
    betas=["server-side-fallback-2026-07-01"],
    fallbacks="default",          # another Claude model may answer if this one declines
)
```

```bash
export OPENAI_API_KEY=...
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

`fit` also takes a Pydantic model. `ask` streams the reply and closes the connection at the first
character that breaks a rule. It then asks once more, quotes the reply and says what was wrong:

```text
$.year: 1492 is not allowed here; 1888 would be
```

A reply that hits the token limit raises `TruncatedError`. Its `partial` holds a valid value, plus the
list of places the model did not finish. A refusal raises `RefusedError`.

### What gets lost on the way

`grammask fit movie.json --for anthropic` prints the schema to send, and this:

```text
$.year: minimum 1888, maximum 2100 is not enforced, so 0 can come back
$.cast: no key twice (checked once the reply is complete)
anthropic accepts this, your schema does not: {"title":"","year":0,"stars":1,"cast":[]}
```

The last line is not a guess by the code that did the rewriting. A separate search compares the two
schemas, and either finds a document that tells them apart or proves that there is none. For OpenAI,
the same schema loses only the `uri` format.

| In your schema | OpenAI | Claude | What grammask sends |
|---|---|---|---|
| `minimum`, `maximum`, `multipleOf` | enforced | refused | Claude: up to 50 integers as an `enum`, otherwise a hint in the description |
| `minLength`, `maxLength` | enforced | **accepted, not enforced** | Claude: a `pattern`, up to 100 characters |
| `minItems`, `maxItems` | enforced | only `minItems` 0 or 1 | Claude: a hint |
| Optional properties | refused | enforced | OpenAI: required but nullable; the null is removed again |
| Maps such as `dict[str, int]` | refused | refused, or **always empty** | A list of key/value pairs, turned back into a map |
| Tuples | not listed | not listed | An object with numbered properties, turned back into a list |
| Recursion | enforced | refused | Claude: written out to a fixed depth, 3 by default |
| `format: "uri"` | refused | enforced | OpenAI: a hint |
| `oneOf`, `not` | refused | refused | Multiplied out into `anyOf` |
| `if`, `dependentRequired` | refused | not listed | Multiplied out into `anyOf` |
| `uniqueItems` | refused | refused | Left out, checked at the end |

Everything in the table is checked on the reply, whether or not the API enforces it. What cannot be
expressed at all raises `UnsupportedError`. This follows both companies' documentation as of
31 December 2026.

For comparison, `transform_schema` in Anthropic's own SDK (2.25.0) turns `cast` into an object
without properties, so it can only come back empty, and moves the range of `stars` into the
description. Its `messages.parse` validates the reply once it is complete.

### With your own client code

`ask` is a convenience for the synchronous SDK clients. The parts work with anything that streams:

```python
fitted = fit(movie, "anthropic")
fitted.request()                          # {"output_config": {...}}, or {"text": {...}} for OpenAI
fitted.tool("save", "Store a movie.")     # a strict tool definition
fitted.read(block.input)                  # checks and converts tool arguments
fitted.exact, fitted.losses, fitted.notes

reader = fitted.reader()
for piece in stream:
    reader.feed(piece)                    # raises ViolationError at the first bad character
    reader.partial()                      # what there is so far, as a valid value
value = reader.finish()
```

`grammask diff old.json new.json` answers a related question: does the new schema still accept
everything the old one did? It prints a counterexample, or that there is none.

## Local models

The engine never looks at the model, so even random noise comes out as valid JSON. This is
`python examples/noise_model.py`, where the "model" returns random logits:

```text
unconstrained:
  ;r]}.#vsearchwcg$3%aUaf"Pm{"]}w?Jo9uB3PP6gLwR#K(;Gn3HeJ<rj#N^'>n+*M.

constrained:
  {"tool":"search","confidence":0.9465817,"when":"0161-12-30","password":"xDE2CqnqEBgv","steps":[{"id":67}]}
  {"tool":"send_email","confidence":1,"when":"3925-11-22","password":"vH2EgWeNO20H","steps":[{"id":83}]}
```

The dates exist, the passwords follow `^(?=.*\d)(?=.*[A-Z])[A-Za-z\d]{8,12}$`, `steps` is
recursive, and generation was cut off at a token limit.

- **Enforces the schema exactly, or refuses it.** Nothing is silently ignored.
- **Handles the awkward parts**: lookahead in patterns, `allOf`, `oneOf`, `not`, `if`/`then`/`else`,
  `patternProperties`, `multipleOf`, numeric bounds and recursive `$ref`.
- **Never walks into a dead end.** `a{3}` combined with `a{5}`, or a required property that can never
  be finished, is found at compile time and not after 200 tokens.
- **Ends cleanly at a token limit.** `completion()` is the shortest text that makes the output
  valid from here, so `max_tokens` no longer means broken JSON.

```python
import tiktoken
from grammask import Grammar, Matcher, Vocab

grammar = Grammar.from_schema({
    "type": "object",
    "properties": {
        "city": {"type": "string", "minLength": 1},
        "days": {"type": "integer", "minimum": 1, "maximum": 14},
    },
    "required": ["city", "days"],
    "additionalProperties": False,
})
vocab = Vocab.from_tiktoken(tiktoken.get_encoding("o200k_base"))

m, out = Matcher(grammar, vocab), b""
for left in reversed(range(max_tokens)):
    token = sample(logits, m.allowed())             # your model goes here
    if token in vocab.eos or not m.fits(token, left):
        break
    m.accept(token)
    out += vocab.tokens[token]
out += m.completion()                               # b"" if it was already complete
```

With Hugging Face `generate`, including beam search:

```python
from grammask.hf import GrammarLogitsProcessor

vocab = Vocab.from_hf(tokenizer, size=model.config.vocab_size)
model.generate(**inputs, logits_processor=[GrammarLogitsProcessor(grammar, vocab)])
```

Also available:

| | |
|---|---|
| `Grammar.from_regex(r"v\d+(\.\d+){2}")`, `Grammar.from_choices([...])` | Constraints other than JSON |
| `m.forced()` | Bytes that must come next, so you can skip the model for them |
| `m.fork()` | An independent copy in constant time, for beams or speculative decoding |
| `m.mask()` | The allowed tokens as an integer bit set |
| `grammask check schema.json`, `grammask sample schema.json` | The same engine on the command line |

## How it works

Everything rests on one operation, the [Brzozowski derivative](https://en.wikipedia.org/wiki/Brzozowski_derivative):
*given what is allowed now, what is allowed after reading this character?* The answer is another
expression, so expressions are the automaton states and no automaton is built in advance.

**Intersection and complement come free.** The derivative of `A & B` is the derivative of each,
intersected. Engines based on NFAs find these operators hard, and most of JSON Schema needs them:

| Schema | Becomes |
|---|---|
| `pattern` with `maxLength` and `format` | `A & B & C` |
| `(?=.*\d).{8,}` | `.*\d.* & .{8,}` |
| `minimum: 3`, `multipleOf: 0.5` | two languages of decimal numerals, intersected |
| `additionalProperties` | any name `& ~(declared names)` |
| `oneOf` with overlapping branches | `(A & ~B) \| (B & ~A)` |

**The stack is part of the expression.** After `[{`, the state is *rest of the object*, then *rest
of the array*. Rules expand only when a byte reaches them, so recursion needs no extra machinery.
States are immutable, which is why forking and rolling back cost nothing.

**Token masks are composed.** A token like `"}],` crosses several grammar levels at once. Scanning
the vocabulary against the top of the stack gives the tokens that fit, plus the positions inside
tokens where that level ended. Only those leftovers are scanned against the next level. "Inside a
string" is therefore scanned once and reused at any depth, for any remaining `maxLength`.

**Comparing two schemas** asks for a document that fits the first and escapes the second. For text
and numbers that is `A & ~B`. An object escapes by breaking at least one condition, in a property
that has to escape in turn. These goals depend on each other in circles if the schemas are recursive,
so answers are added until nothing changes. If the first goal has none by then, the proof is complete.

**Checking a stream** has one difficulty: the grammar knows one spelling of every value, and models
use others, such as `\u4e2d` for 中 or `1e2` for 100. The reader respells each token before the
grammar sees it, and holds numbers back until they end.

A tour of the code, in reading order:

| File | What is in it |
|---|---|
| [`regex.py`](src/grammask/regex.py) | The algebra: derivatives, emptiness, interning |
| [`pattern.py`](src/grammask/pattern.py) | ECMA-262 patterns; lookahead through continuations |
| [`numbers.py`](src/grammask/numbers.py) | Numeric bounds as languages of digits |
| [`schema.py`](src/grammask/schema.py) | Constraints into alternatives; satisfiability as a least fixpoint |
| [`grammar.py`](src/grammask/grammar.py) | Byte-level grammar, UTF-8 and JSON escapes |
| [`shortest.py`](src/grammask/shortest.py) | The shortest valid ending from any state |
| [`vocab.py`](src/grammask/vocab.py) | Token trie, compositional scans, length buckets |
| [`compare.py`](src/grammask/compare.py) | A document that tells two schemas apart, or a proof that there is none |
| [`encode.py`](src/grammask/encode.py) | Any schema in the few constructs hosted APIs know, and the way back |
| [`providers.py`](src/grammask/providers.py) | The rules of OpenAI and Anthropic, and what they do not enforce |
| [`reader.py`](src/grammask/reader.py) | Checking a reply while it arrives |
| [`clients.py`](src/grammask/clients.py) | Requests, retries and stop reasons with both SDKs |

## How it is tested

The claim is that the grammar accepts a document *if and only if* the schema does. Each layer is
compared with an independent implementation:

| Check | Compared with | Result |
|---|---|---|
| Official JSON Schema test suite, draft 2020-12 | The suite's verdicts | 1,468 correct, no invalid document accepted, 38 valid strings rejected on purpose (see below), 912 refused |
| Random schemas and documents, both directions | `jsonschema` | 3,000 schemas per run, 25 documents for each that compiles |
| Random patterns with lookahead and anchors | Python's `re` | 48,000 strings per run, twice each |
| Token masks | Feeding every token byte by byte | 2,000 states per run |
| Numeric bounds and multiples | `decimal` arithmetic | 6,000 values per run |

| Schema comparison | `jsonschema`, on every counterexample and on documents of both schemas | 1,760 pairs per run |
| Schemas sent to OpenAI | A second copy of the rules, and OpenAI's own [schema check](https://github.com/openai/openai-python/blob/3b72e6a13e23e746405fd3fe0b30746cda2c5532/examples/check_job_inputs.py) | 960 random schemas per run |
| Schemas sent to Claude | A second copy of the rules, and the transformation in Anthropic's SDK | 960 random schemas per run |
| Values read back from replies | `jsonschema`, with the original schema | About 6 replies for each schema that can be sent |
| Streaming reader | `jsonschema`, with random spellings, cut at random places | 4,200 replies per run |
| `ask` | Both official SDKs, against a local server that speaks their streaming formats | 21 situations |

**Not tested: the real APIs.** The schemas follow the documentation and pass the checks above, but
neither company has seen them yet. `python examples/ask.py openai "Ada Lovelace"` (or `anthropic`)
tries it with your own account and makes one or two paid requests.

"Refused" means the schema uses something listed below as unsupported and raised an error. These
tests found several real bugs before the first release, including one that showed up in only about
one of 15,000 random schemas.

## Speed

`benchmarks/bench.py`, with the 200,019 tokens of `o200k_base`, on an Apple M5 with Python
3.12. Times are milliseconds per mask:

| Schema | p50 | p90 | p99 | Worst |
|---|---:|---:|---:|---:|
| flat record | 0.001 | 0.044 | 23 | 126 |
| bounded strings | 0.002 | 0.030 | 1 | 155 |
| password with lookahead | 0.002 | 53 | 72 | 121 |
| recursive tree | 0.002 | 0.020 | 0.398 | 5 |

States seen before cost a dictionary lookup. The slow cases are new states of complicated patterns,
where most of the vocabulary has to be tried. If you serve many users, use an engine written in a
compiled language, such as [llguidance](https://github.com/guidance-ai/llguidance) or
[XGrammar](https://github.com/mlc-ai/xgrammar). This one is for understanding how they work, for
experiments, and for schemas where being exact matters more than microseconds.

For hosted models none of this matters much: fitting and comparing the movie schema above takes 4 ms,
and the reader checks about 800,000 characters per second.

## What is supported

| | |
|---|---|
| Any type | `type`, `enum`, `const`, `allOf`, `anyOf`, `oneOf`, `not`, `if`/`then`/`else`, local `$ref`, `$defs`, `$anchor` |
| Strings | `minLength`, `maxLength`, `pattern`, `format`: `date`, `time`, `date-time`, `duration`, `uuid`, `ipv4`, `ipv6`, `hostname`, `email`, `uri` |
| Numbers | `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `multipleOf` |
| Arrays | `items`, `prefixItems`, `minItems`, `maxItems` |
| Objects | `properties`, `required`, `additionalProperties`, `patternProperties`, `propertyNames`, `minProperties`, `maxProperties`, `dependentRequired`, `dependentSchemas` |
| Patterns | Everything in ECMA-262 except back-references, lookbehind, `\b`, and assertions inside a repeated group |

This is what the engine takes for local models and for comparing.

**Refused with an error:** `uniqueItems` (except in `fit`), `contains`, `unevaluatedProperties`, `unevaluatedItems`,
`$dynamicRef`, references to other documents, other formats, `minProperties` above the number of
required properties plus one (unless extra properties are forbidden), and `not` around schemas that
constrain every array item or every unnamed property.

**Narrower than the schema, on purpose:**

- Declared properties come in the order they are written. Pass `property_order="any"` to change that.
- Values have one spelling: `5` for integers and not `5.0`, and only the string escapes JSON requires.
- Numbers use exponents only if the schema puts no condition on them.
- Leap seconds, quoted e-mail names and Punycode host names are never generated.

**For OpenAI and Claude:**

- Claude 5.5 and earlier may change the capitalization of `enum` values. The reader treats that as a
  violation. These models also have lower limits for optional and nullable properties.
- Anthropic does not publish how large a schema may be, so a big one can still be refused.
- With `depth`, a tree for Claude ends at that depth. If yours are deeper, use a flat list in which
  every item names its parent.
- `ask` does not run tools and does not take asynchronous clients. Use `tool`, `read` and `reader`.

## Development

```bash
uv sync
git clone --depth 1 https://github.com/json-schema-org/JSON-Schema-Test-Suite tests/JSON-Schema-Test-Suite
uv run pytest
```

## License

[MIT](LICENSE)
