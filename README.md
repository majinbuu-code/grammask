# grammask

[![CI](https://github.com/majinbuu-code/grammask/actions/workflows/ci.yml/badge.svg)](https://github.com/majinbuu-code/grammask/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**English** | [中文](README.zh-CN.md)

Constrained decoding for language models, in readable pure Python. You give it a JSON Schema;
at every step it tells your sampling loop which tokens may come next. The output is valid
because nothing else can be generated.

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

## What it does

- **Enforces the schema exactly, or refuses it.** A keyword it cannot handle raises
  `UnsupportedError` when the schema is compiled. Nothing is silently ignored.
- **Handles the awkward parts**: lookahead in patterns, `allOf`, `oneOf`, `not`, `if`/`then`/`else`,
  `patternProperties`, `multipleOf`, numeric bounds and recursive `$ref`.
- **Never walks into a dead end.** `a{3}` combined with `a{5}`, or a required property that can never
  be finished, is found at compile time and not after 200 tokens.
- **Ends cleanly at a token limit.** `completion()` is the shortest text that makes the output
  valid from here, so `max_tokens` no longer means broken JSON.
- **Has no dependencies.** Under 3,000 lines of typed Python.

## Quick start

```bash
pip install git+https://github.com/majinbuu-code/grammask
```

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

A tour of the code, in reading order:

| File | What is in it |
|---|---|
| [`regex.py`](src/grammask/regex.py) | The algebra: derivatives, emptiness, interning |
| [`pattern.py`](src/grammask/pattern.py) | ECMA-262 patterns; lookahead through continuations |
| [`numbers.py`](src/grammask/numbers.py) | Numeric bounds as languages of digits |
| [`schema.py`](src/grammask/schema.py) | Constraints into alternatives; satisfiability as a least fixpoint |
| [`grammar.py`](src/grammask/grammar.py) | Byte-level grammar, UTF-8 and JSON escapes |
| [`vocab.py`](src/grammask/vocab.py) | Token trie, compositional scans, length buckets |
| [`shortest.py`](src/grammask/shortest.py) | The shortest valid ending from any state |

## How it is tested

The claim is that the grammar accepts a document *if and only if* the schema does. Each layer is
compared with an independent implementation:

| Check | Compared with | Result |
|---|---|---|
| Official JSON Schema test suite, draft 2020-12 | The suite's verdicts | 1,364 correct, no invalid document accepted, 38 valid strings rejected on purpose (see below), 1,016 refused |
| Random schemas and documents, both directions | `jsonschema` | 3,000 schemas per run, 25 documents for each that compiles |
| Random patterns with lookahead and anchors | Python's `re` | 48,000 strings per run, twice each |
| Token masks | Feeding every token byte by byte | 2,000 states per run |
| Numeric bounds and multiples | `decimal` arithmetic | 6,000 values per run |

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

## What is supported

| | |
|---|---|
| Any type | `type`, `enum`, `const`, `allOf`, `anyOf`, `oneOf`, `not`, `if`/`then`/`else`, local `$ref`, `$defs`, `$anchor` |
| Strings | `minLength`, `maxLength`, `pattern`, `format`: `date`, `time`, `date-time`, `duration`, `uuid`, `ipv4`, `hostname`, `email` |
| Numbers | `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `multipleOf` |
| Arrays | `items`, `prefixItems`, `minItems`, `maxItems` |
| Objects | `properties`, `required`, `additionalProperties`, `patternProperties`, `propertyNames`, `minProperties`, `maxProperties`, `dependentRequired`, `dependentSchemas` |
| Patterns | Everything in ECMA-262 except back-references, lookbehind, `\b`, and assertions inside a repeated group |

**Refused with an error:** `uniqueItems`, `contains`, `unevaluatedProperties`, `unevaluatedItems`,
`$dynamicRef`, references to other documents, other formats, `minProperties` above the number of
required properties plus one (unless extra properties are forbidden), and `not` around schemas that
constrain every array item or every unnamed property.

**Narrower than the schema, on purpose:**

- Declared properties come in the order they are written. Pass `property_order="any"` to change that.
- Values have one spelling: `5` for integers and not `5.0`, and only the string escapes JSON requires.
- Numbers use exponents only if the schema puts no condition on them.
- Leap seconds, quoted e-mail names and Punycode host names are never generated.

## Development

```bash
uv sync
git clone --depth 1 https://github.com/json-schema-org/JSON-Schema-Test-Suite tests/JSON-Schema-Test-Suite
uv run pytest
```

## License

[MIT](LICENSE)
