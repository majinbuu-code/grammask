# Changelog

## 0.2.0

Works with OpenAI and Claude, not only with models that you run yourself.

- `fit(schema, "openai")` and `fit(schema, "anthropic")` rewrite a schema for structured outputs or
  strict tools. Maps, tuples, recursion and optional properties are encoded where the API does not
  take them, and decoded again. `Fit.losses` lists every rule that is not enforced, with an example.
- `counterexample(a, b)` finds a document that fits one schema and not the other, or proves that
  there is none. `Fit` uses it to check its own work.
- `Reader` checks a reply while it streams in, stops at the first character that breaks the schema,
  and turns a reply that was cut off into a valid value plus a list of what is missing.
- `Fit.ask` sends the request with the official SDKs, hangs up on a bad reply and asks again.
- `grammask fit` and `grammask diff` on the command line.
- The formats `ipv6` and `uri`.

Not tested yet: the real APIs. The requests follow both companies' documentation and were tested with
their official SDKs against a local server.

## 0.1.0

First release.

- JSON Schema (draft 2020-12), regular expressions and fixed choices as grammars. A schema is
  enforced exactly or refused with `UnsupportedError`; see the README for what is supported.
- Patterns with lookahead, `allOf`, `oneOf`, `not`, `if`/`then`/`else` and recursive `$ref`.
- `Matcher`: token masks, forced bytes, constant-time forks, and the shortest valid ending for
  stopping cleanly at a token limit.
- Vocabularies from tiktoken and Hugging Face tokenizers, and a logits processor for
  `transformers`, including beam search.
- `grammask check`, `grammask sample` and `grammask test` on the command line.
