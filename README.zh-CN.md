# grammask

[English](README.md) | **中文**

用可读的纯 Python 写成的大模型**约束解码**引擎。给它一份 JSON Schema，它在每一步告诉采样循环哪些 token 可以选。
输出一定合法，因为不合法的内容根本生成不出来。

引擎不看模型，所以连随机噪声也能写出合法 JSON。下面是 `python examples/noise_model.py` 的输出，其中的“模型”只会返回随机数：

```text
不加约束：
  ;r]}.#vsearchwcg$3%aUaf"Pm{"]}w?Jo9uB3PP6gLwR#K(;Gn3HeJ<rj#N^'>n+*M.

加上约束：
  {"tool":"search","confidence":0.9465817,"when":"0161-12-30","password":"xDE2CqnqEBgv","steps":[{"id":67}]}
  {"tool":"send_email","confidence":1,"when":"3925-11-22","password":"vH2EgWeNO20H","steps":[{"id":83}]}
```

日期真实存在，密码符合 `^(?=.*\d)(?=.*[A-Z])[A-Za-z\d]{8,12}$`，`steps` 是递归结构，而且生成过程受 token 上限限制。

## 特点

- **要么精确执行，要么明确拒绝。** 遇到处理不了的关键字，编译时就抛出 `UnsupportedError`，不会悄悄忽略。
- **能处理麻烦的部分**：正则里的 lookahead、`allOf`、`oneOf`、`not`、`if`/`then`/`else`、`patternProperties`、
  `multipleOf`、数值范围、递归 `$ref`。
- **不会走进死胡同。** `a{3}` 和 `a{5}` 同时要求、必填字段永远写不完，这类矛盾在编译时就能发现，不用等到生成了 200 个 token 之后。
- **到 token 上限也能正常收尾。** `completion()` 给出从当前位置到合法结尾的最短文本，`max_tokens` 不再等于残缺的 JSON。
- **没有任何依赖。** 不到 3000 行带类型标注的 Python。

## 快速开始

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

按这个顺序读代码最顺：[`regex.py`](src/grammask/regex.py) → [`pattern.py`](src/grammask/pattern.py) →
[`numbers.py`](src/grammask/numbers.py) → [`schema.py`](src/grammask/schema.py) →
[`grammar.py`](src/grammask/grammar.py) → [`vocab.py`](src/grammask/vocab.py) →
[`shortest.py`](src/grammask/shortest.py)。

## 怎么验证

目标是“语法接受一份文档，**当且仅当** schema 认为它合法”。每一层都和独立的实现对比：

| 检查 | 对比对象 | 结果 |
|---|---|---|
| JSON Schema 官方测试集（2020-12） | 官方答案 | 1364 条正确，没有放过任何非法文档，38 条合法字符串有意不收（见下），1016 条明确拒绝 |
| 随机 schema 和文档，双向检查 | `jsonschema` | 每次 3000 份 schema，能编译的各测 25 份文档 |
| 带 lookahead 和锚点的随机正则 | Python `re` | 每次 48000 个字符串，各测两种匹配 |
| token 掩码 | 逐个 token、逐个字节暴力验证 | 每次 2000 个状态 |
| 数值范围和倍数 | `decimal` 精确计算 | 每次 6000 个数 |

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

## 边界

**明确拒绝：** `uniqueItems`、`contains`、`unevaluatedProperties`、`unevaluatedItems`、`$dynamicRef`、引用其他文档、
未列出的 `format`，以及正则里的反向引用、lookbehind、`\b`。

**有意比 schema 更窄：** 字段默认按声明顺序输出（可设 `property_order="any"`）；整数只写 `5` 不写 `5.0`；
不生成闰秒、带引号的邮箱名和 Punycode 域名。

完整清单见[英文版](README.md#what-is-supported)。

## 许可证

[MIT](LICENSE)
