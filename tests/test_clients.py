"""``Fit.ask`` with the official SDKs, against a local server."""

import json

import pytest
from fake_apis import anthropic_events, openai_events, serve

from grammask import GrammaskError, RefusedError, TruncatedError, ViolationError, fit

openai = pytest.importorskip("openai")
anthropic = pytest.importorskip("anthropic")

PERSON = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer", "minimum": 0, "maximum": 120},
        "scores": {"type": "object", "additionalProperties": {"type": "number"}},
        "nickname": {"type": "string"},
    },
    "required": ["name", "age", "scores"],
}
VALUE = {"name": "Ada", "age": 36, "scores": {"math": 9.5}}
SENT = {"name": "Ada", "age": 36, "scores": [{"key": "math", "value": 9.5}]}
GOOD = {"openai": json.dumps({**SENT, "nickname": None}), "anthropic": json.dumps(SENT, indent=1)}
BAD = '{"name": "Ada", "age": 360, "scores": [' + '{"key": "x", "value": 1}, ' * 30


@pytest.fixture
def api():
    with serve() as api:
        yield api


def ask(api, provider, **extra):
    fitted = fit(PERSON, provider)
    if provider == "openai":
        client = openai.OpenAI(api_key="test", base_url=f"{api.url}/v1", max_retries=0)
        return fitted.ask(client, model="fake", input="Who?", **extra)
    client = anthropic.Anthropic(api_key="test", base_url=api.url, max_retries=0)
    turns = [{"role": "user", "content": "Who?"}]
    return fitted.ask(client, model="fake", max_tokens=100, messages=turns, **extra)


def events(provider, text):
    return openai_events(text) if provider == "openai" else anthropic_events(text)


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
class TestBoth:
    def test_a_good_reply(self, api, provider):
        api.replies = [events(provider, GOOD[provider])]
        reply = ask(api, provider)
        assert reply.value == VALUE
        assert (reply.attempts, reply.problems) == (1, ())
        assert reply.response.id
        ((path, _, body),) = api.requests
        assert body["stream"] is True
        if provider == "openai":
            assert path == "/v1/responses"
            form = body["text"]["format"]
            assert (form["type"], form["strict"], form["name"]) == ("json_schema", True, "reply")
        else:
            assert path == "/v1/messages"
            form = body["output_config"]["format"]
            assert form["type"] == "json_schema"
        assert form["schema"] == fit(PERSON, provider).schema

    def test_hangs_up_at_the_mistake_and_says_what_it_was(self, api, provider):
        bad = events(provider, BAD)
        api.replies = [bad, events(provider, GOOD[provider])]
        reply = ask(api, provider)
        assert reply.value == VALUE
        assert reply.attempts == 2
        (problem,) = reply.problems
        assert (problem.path, problem.reply) == ("$.age", '{"name": "Ada", "age": 360,')
        assert api.sent[0] < len(bad) / 4  # the rest was never sent
        turns = api.requests[1][2]["input" if provider == "openai" else "messages"]
        assert [turn["role"] for turn in turns] == ["user", "user"]
        assert turns[0]["content"] == "Who?"
        assert "$.age: 360 is not allowed here; 0 would be" in turns[1]["content"]

    def test_gives_up_after_the_last_attempt(self, api, provider):
        api.replies = [events(provider, BAD)] * 3
        with pytest.raises(ViolationError, match="360 is not allowed") as caught:
            ask(api, provider, attempts=3)
        assert caught.value.reply.endswith("360,")
        assert len(api.requests) == 3

    def test_text_that_is_not_json(self, api, provider):
        api.replies = [events(provider, "Sorry, what?"), events(provider, GOOD[provider])]
        assert ask(api, provider).attempts == 2

    def test_errors_of_the_sdk_are_left_alone(self, api, provider):
        api.replies = [400]
        sdk = openai if provider == "openai" else anthropic
        with pytest.raises(sdk.BadRequestError):
            ask(api, provider)
        assert len(api.requests) == 1

    def test_own_options_are_kept(self, api, provider):
        api.replies = [events(provider, GOOD[provider])]
        if provider == "openai":
            ask(api, provider, text={"verbosity": "low"})
            assert api.requests[0][2]["text"]["verbosity"] == "low"
        else:
            ask(api, provider, output_config={"effort": "low"})
            assert api.requests[0][2]["output_config"]["effort"] == "low"


def test_openai_refuses(api):
    api.replies = [openai_events(refusal="I cannot help with that.")]
    with pytest.raises(RefusedError, match="I cannot help with that"):
        ask(api, "openai")
    assert len(api.requests) == 1


def test_openai_runs_out_of_tokens(api):
    text = GOOD["openai"][:20]
    api.replies = [openai_events(text, end="response.incomplete", reason="max_output_tokens")]
    with pytest.raises(TruncatedError, match="max_output_tokens") as caught:
        ask(api, "openai")
    assert caught.value.partial.value["name"] == "Ada"
    assert "$.age" in caught.value.partial.unfinished


def test_openai_filters_the_reply(api):
    api.replies = [openai_events('{"na', end="response.incomplete", reason="content_filter")]
    with pytest.raises(RefusedError, match="content_filter"):
        ask(api, "openai")


def test_openai_fails(api):
    api.replies = [openai_events(end="response.failed", error="out of order")]
    with pytest.raises(GrammaskError, match="out of order"):
        ask(api, "openai")


def test_claude_refuses_in_the_middle(api):
    details = {"type": "refusal", "category": "cyber", "explanation": "Not this."}
    api.replies = [anthropic_events('{"name": "A', stop="refusal", details=details)]
    with pytest.raises(RefusedError, match="Not this"):
        ask(api, "anthropic")
    assert len(api.requests) == 1


def test_claude_runs_out_of_tokens(api):
    api.replies = [anthropic_events('{"name": "Ada", "age": 3', stop="max_tokens")]
    with pytest.raises(TruncatedError, match="max_tokens") as caught:
        ask(api, "anthropic")
    assert "$.age" in caught.value.partial.unfinished  # 3 could have become 36


def test_claude_could_not_keep_to_the_schema(api):
    failed = anthropic_events('{"name": "Ada"', stop="schema_enforcement_failed")
    api.replies = [failed, anthropic_events(GOOD["anthropic"])]
    assert ask(api, "anthropic").attempts == 2


def test_claude_talks_before_it_uses_a_server_tool(api):
    search = {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}}
    api.replies = [anthropic_events("Let me look.", search, GOOD["anthropic"])]
    tools = [{"type": "web_search_20260318", "name": "web_search"}]
    reply = ask(api, "anthropic", tools=tools)
    assert (reply.value, reply.attempts) == (VALUE, 1)


def test_another_claude_model_takes_over(api):
    text = GOOD["anthropic"]
    switch = {"type": "fallback", "from": {"model": "fake"}, "to": {"model": "other"}}
    api.replies = [anthropic_events(text[:15], switch, text[15:])]
    beta = "server-side-fallback-2026-07-01"
    reply = ask(api, "anthropic", betas=[beta], fallbacks="default")
    assert (reply.value, reply.attempts) == (VALUE, 1)
    path, headers, body = api.requests[0]
    assert path.startswith("/v1/messages")
    assert beta in {k.lower(): v for k, v in headers.items()}["anthropic-beta"]
    assert body["fallbacks"] == "default"


def test_tool_arguments():
    tool = fit(PERSON, "openai").tool("save_person", "Store a person.")
    assert (tool["type"], tool["strict"]) == ("function", True)
    assert tool["parameters"]["required"] == ["name", "age", "scores", "nickname"]
    fitted = fit(PERSON, "anthropic")
    assert fitted.tool("save_person", "Store a person.")["input_schema"] == fitted.schema
    assert fitted.read(SENT) == VALUE
    with pytest.raises(ViolationError, match=r"\$\.age: -1 is not allowed"):
        fitted.read({**SENT, "age": -1})
