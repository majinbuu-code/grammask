# Changelog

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
