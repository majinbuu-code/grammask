# grammask

[English](README.md) | **中文**

让大模型的输出**一定**符合你的 JSON Schema，而且能证明这一点。纯 Python，没有任何依赖。

- **用 OpenAI 或 Claude 时**：两家都在自己的服务器上约束输出，但各自只接受 JSON Schema 的一部分，真正执行的又比接受的少。
  grammask 把你的 schema 改写成对方能接受的样子，明确告诉你丢了哪些规则，并在回复**边到边收**的过程中按全部规则检查。
- **用本地模型时**：grammask 自己就是约束引擎。它在每一步告诉采样循环哪些 token 可以选，不合法的内容根本生成不出来。

两边用的是同一个引擎，它能回答这样的问题：“有没有一份文档，这个 schema 允许、那个 schema 不允许？”

## 接入 OpenAI 和 Claude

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

用 OpenAI 官方 SDK：

```python
from openai import OpenAI

reply = fit(movie, "openai").ask(OpenAI(), model="gpt-6.3-astra", input="介绍电影《异形》。")
reply.value       # {"title": "异形", "year": 1979, ..., "cast": {"Ripley": "Sigourney Weaver"}}
```

用 Anthropic 官方 SDK：

```python
from anthropic import Anthropic

reply = fit(movie, "anthropic").ask(
    Anthropic(),
    model="claude-opus-5-6",      # 需要 30 天数据保留；不满足时可用 claude-opus-5-5
    max_tokens=16_000,
    messages=[{"role": "user", "content": "介绍电影《异形》。"}],
    betas=["server-side-fallback-2026-07-01"],
    fallbacks="default",          # 这个模型拒绝回答时，允许另一个 Claude 模型接手
)
```

```bash
export OPENAI_API_KEY=...
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

`fit` 也接受 Pydantic 模型。`ask` 以流式接收回复，读到第一个违反规则的字符就立刻断开，然后再问一次，
并附上刚才的回复和具体错误：

```text
$.year: 1492 is not allowed here; 1888 would be
```

碰到 token 上限会抛出 `TruncatedError`，其中的 `partial` 是一份补全后的合法值，外加“哪些位置模型没写完”的清单。
模型拒绝回答则抛出 `RefusedError`。

### 路上丢了什么

`grammask fit movie.json --for anthropic` 会输出要发送的 schema，以及这份报告：

```text
$.year: minimum 1888, maximum 2100 is not enforced, so 0 can come back
$.cast: no key twice (checked once the reply is complete)
anthropic accepts this, your schema does not: {"title":"","year":0,"stars":1,"cast":[]}
```

最后一行不是改写代码的自我评价，而是另一套独立的搜索比较两份 schema 得出的：要么找到一份能区分它们的文档，要么证明不存在。
同一份 schema 发给 OpenAI 时，只会丢掉 `uri` 这一个格式。

| 你的 schema 里有 | OpenAI | Claude | grammask 怎么发 |
|---|---|---|---|
| `minimum`、`maximum`、`multipleOf` | 执行 | 拒绝 | Claude：不超过 50 个整数就列成 `enum`，否则写进描述 |
| `minLength`、`maxLength` | 执行 | **接受，但不执行** | Claude：100 个字符以内改成 `pattern` |
| `minItems`、`maxItems` | 执行 | 只支持 `minItems` 为 0 或 1 | Claude：写进描述 |
| 可选字段 | 拒绝 | 执行 | OpenAI：改成必填但可为 null，读回时再去掉 |
| 字典，如 `dict[str, int]` | 拒绝 | 拒绝，或者**永远是空的** | 改成键值对列表，读回时还原成字典 |
| 元组 | 文档未列出 | 文档未列出 | 改成带编号字段的对象，读回时还原成列表 |
| 递归 | 执行 | 拒绝 | Claude：展开到固定深度，默认 3 层 |
| `format: "uri"` | 拒绝 | 执行 | OpenAI：写进描述 |
| `oneOf`、`not` | 拒绝 | 拒绝 | 展开成 `anyOf` |
| `if`、`dependentRequired` | 拒绝 | 文档未列出 | 展开成 `anyOf` |
| `uniqueItems` | 拒绝 | 拒绝 | 不发送，收完后检查 |

不管对方执不执行，表里的规则都会在回复上检查一遍。完全无法表达的 schema 会抛出 `UnsupportedError`。
以上依据两家 2026 年 12 月 31 日的官方文档。

作为对比：Anthropic 官方 SDK（2.25.0）的 `transform_schema` 会把 `cast` 变成没有字段的对象，所以只能返回空的；
`stars` 的范围则被移进描述。它的 `messages.parse` 在回复完整之后才校验。

### 用你自己的请求代码

`ask` 只是给同步 SDK 用的便捷方法。拆开的零件可以配合任何流式来源：

```python
fitted = fit(movie, "anthropic")
fitted.request()                          # {"output_config": {...}}，OpenAI 则是 {"text": {...}}
fitted.tool("save", "保存一部电影。")       # 严格模式的工具定义
fitted.read(block.input)                  # 检查并还原工具参数
fitted.exact, fitted.losses, fitted.notes

reader = fitted.reader()
for piece in stream:
    reader.feed(piece)                    # 读到第一个错误字符就抛出 ViolationError
    reader.partial()                      # 到目前为止的内容，补全成合法的值
value = reader.finish()
```

`grammask diff old.json new.json` 回答一个相关的问题：旧 schema 接受的内容，新 schema 还都接受吗？
它会给出一个反例，或者说明不存在反例。

## 接入本地模型

引擎不看模型，所以连随机噪声也能写出合法 JSON。下面是 `python examples/noise_model.py` 的输出，其中的“模型”只会返回随机数：

```text
不加约束：
  ;r]}.#vsearchwcg$3%aUaf"Pm{"]}w?Jo9uB3PP6gLwR#K(;Gn3HeJ<rj#N^'>n+*M.

加上约束：
  {"tool":"search","confidence":0.9465817,"when":"0161-12-30","password":"xDE2CqnqEBgv","steps":[{"id":67}]}
  {"tool":"send_email","confidence":1,"when":"3925-11-22","password":"vH2EgWeNO20H","steps":[{"id":83}]}
```

日期真实存在，密码符合 `^(?=.*\d)(?=.*[A-Z])[A-Za-z\d]{8,12}$`，`steps` 是递归结构，而且生成过程受 token 上限限制。

- **要么精确执行，要么明确拒绝。** 遇到处理不了的关键字，编译时就抛出 `UnsupportedError`，不会悄悄忽略。
- **能处理麻烦的部分**：正则里的 lookahead、`allOf`、`oneOf`、`not`、`if`/`then`/`else`、`patternProperties`、
  `multipleOf`、数值范围、递归 `$ref`。
- **不会走进死胡同。** `a{3}` 和 `a{5}` 同时要求、必填字段永远写不完，这类矛盾在编译时就能发现，不用等到生成了 200 个 token 之后。
- **到 token 上限也能正常收尾。** `completion()` 给出从当前位置到合法结尾的最短文本，`max_tokens` 不再等于残缺的 JSON。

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
    token = sample(logits, m.allowed())             # 这里换成你的模型
    if token in vocab.eos or not m.fits(token, left):
        break
    m.accept(token)
    out += vocab.tokens[token]
out += m.completion()                               # 已经完整时是 b""
```

配合 Hugging Face 的 `generate`（支持 beam search）：

```python
from grammask.hf import GrammarLogitsProcessor

vocab = Vocab.from_hf(tokenizer, size=model.config.vocab_size)
model.generate(**inputs, logits_processor=[GrammarLogitsProcessor(grammar, vocab)])
```

## 原理

整个引擎只靠一个运算：[Brzozowski 导数](https://en.wikipedia.org/wiki/Brzozowski_derivative)，也就是
“已知现在允许什么，读入一个字符之后还允许什么”。答案仍是一个表达式，所以表达式本身就是自动机的状态，不需要提前构造自动机。

- **交集和补集不用额外代价。** `A & B` 的导数就是两边各自求导再取交集。JSON Schema 大部分难点都能写成交集和补集：
  `pattern` 加 `maxLength` 是 `A & B`，`(?=.*\d).{8,}` 是 `.*\d.* & .{8,}`，`additionalProperties` 是“任意名字 & ~已声明的名字”。
- **栈就在表达式里。** 读完 `[{` 之后，状态是“对象的剩余部分”接“数组的剩余部分”。规则用到时才展开，所以递归不需要额外机制。
  状态不可变，分叉和回退都只是保留一个引用。
- **token 掩码可以拼接。** `"}],` 这样的 token 一次跨越好几层语法。先用栈顶扫描词表，得到合适的 token 和“在 token 中途结束”的位置，
  再只拿这些位置去扫描下一层。因此“字符串内部”只需扫描一次，任何深度、任何剩余 `maxLength` 都能复用。
- **比较两份 schema**，就是找一份符合前者、又能“逃出”后者的文档。文本和数字直接算 `A & ~B`；对象只要违反任意一个条件就算逃出，
  而那个条件所在的字段又要继续逃。递归的 schema 会让这些问题互相依赖，所以不断补充已知答案，直到不再变化；
  如果最初的问题仍没有答案，证明就完成了。
- **检查流式回复**的难点在写法：语法里每个值只有一种写法，模型却可能把“中”写成 `\u4e2d`、把 100 写成 `1e2`。
  所以每个 token 先换成标准写法再检查，数字则要等它结束才判断。

按这个顺序读代码最顺：[`regex.py`](src/grammask/regex.py) → [`pattern.py`](src/grammask/pattern.py) →
[`numbers.py`](src/grammask/numbers.py) → [`schema.py`](src/grammask/schema.py) →
[`grammar.py`](src/grammask/grammar.py) → [`shortest.py`](src/grammask/shortest.py) →
[`vocab.py`](src/grammask/vocab.py) → [`compare.py`](src/grammask/compare.py) →
[`encode.py`](src/grammask/encode.py) → [`providers.py`](src/grammask/providers.py) →
[`reader.py`](src/grammask/reader.py) → [`clients.py`](src/grammask/clients.py)。

## 怎么验证

目标是“语法接受一份文档，**当且仅当** schema 认为它合法”。每一层都和独立的实现对比：

| 检查 | 对比对象 | 结果 |
|---|---|---|
| JSON Schema 官方测试集（2020-12） | 官方答案 | 1468 条正确，没有放过任何非法文档，38 条合法字符串有意不收（见下），912 条明确拒绝 |
| 随机 schema 和文档，双向检查 | `jsonschema` | 每次 3000 份 schema，能编译的各测 25 份文档 |
| 带 lookahead 和锚点的随机正则 | Python `re` | 每次 48000 个字符串，各测两种匹配 |
| token 掩码 | 逐个 token、逐个字节暴力验证 | 每次 2000 个状态 |
| 数值范围和倍数 | `decimal` 精确计算 | 每次 6000 个数 |
| 比较两份 schema | `jsonschema`，检查每个反例，以及两边各自的文档 | 每次 1760 对 |
| 发给 OpenAI 的 schema | 另写一遍的规则，加上 OpenAI 官方的[检查程序](https://github.com/openai/openai-python/blob/3b72e6a13e23e746405fd3fe0b30746cda2c5532/examples/check_job_inputs.py) | 每次 960 份随机 schema |
| 发给 Claude 的 schema | 另写一遍的规则，加上 Anthropic SDK 自带的转换 | 每次 960 份随机 schema |
| 从回复读回的值 | `jsonschema`，用原始 schema | 每份能发送的 schema 约 6 条回复 |
| 流式检查 | `jsonschema`，随机写法，随机切断 | 每次 4200 条回复 |
| `ask` | 两家官方 SDK，连接一个使用真实流式格式的本地服务器 | 21 种情况 |

**还没测过的：真实 API。** 这些 schema 依照官方文档生成，也通过了上面的检查，但还没有真正发给过两家公司。
`python examples/ask.py openai "Ada Lovelace"`（或 `anthropic`）可以用你自己的账号试一次，会产生一到两次付费请求。

## 速度

`benchmarks/bench.py`，`o200k_base` 的 200019 个 token，Apple M5，Python 3.12，单位毫秒：

| Schema | p50 | p90 | p99 | 最慢 |
|---|---:|---:|---:|---:|
| flat record | 0.001 | 0.044 | 23 | 126 |
| bounded strings | 0.002 | 0.030 | 1 | 155 |
| password with lookahead | 0.002 | 53 | 72 | 121 |
| recursive tree | 0.002 | 0.020 | 0.398 | 5 |

见过的状态只需查一次字典；慢的是复杂正则的新状态，要把大半个词表试一遍。如果要服务大量用户，请用编译型语言写的引擎，
例如 [llguidance](https://github.com/guidance-ai/llguidance) 或 [XGrammar](https://github.com/mlc-ai/xgrammar)。
这个项目适合用来弄懂原理、做实验，以及精确比微秒更重要的场合。

用托管模型时这些几乎可以忽略：上面的电影 schema，转换加比较共 4 毫秒；流式检查每秒约 80 万个字符。

## 边界

**明确拒绝：** `uniqueItems`（`fit` 除外）、`contains`、`unevaluatedProperties`、`unevaluatedItems`、`$dynamicRef`、引用其他文档、
未列出的 `format`，以及正则里的反向引用、lookbehind、`\b`。

**有意比 schema 更窄：** 字段默认按声明顺序输出（可设 `property_order="any"`）；整数只写 `5` 不写 `5.0`；
不生成闰秒、带引号的邮箱名和 Punycode 域名。

**OpenAI 和 Claude 方面：**

- Claude 5.5 及更早的模型可能改变 `enum` 值的大小写，这里会当成违反规则。它们对可选字段和可空字段的数量限制也更低。
- Anthropic 没有公布 schema 的大小上限，所以很大的 schema 仍可能被拒绝。
- 发给 Claude 的树到 `depth` 层为止。需要更深时，请改用扁平列表，每一项写明父节点的名字。
- `ask` 不负责执行工具，也不支持异步客户端，这两种情况请用 `tool`、`read` 和 `reader`。

完整清单见[英文版](README.md#what-is-supported)。

## 许可证

[MIT](LICENSE)
