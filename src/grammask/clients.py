"""Asking OpenAI or Claude for a value that fits, with the official SDKs.

The SDK clients are passed in and only their public streaming interface is used,
so grammask itself still depends on nothing.  One request goes like this: send the
schema the provider can enforce, check the reply against the full one while it
arrives, and hang up at the first character that breaks it.  Then ask again,
quoting the reply and saying what was wrong with it.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .errors import GrammaskError, RefusedError, TruncatedError, ViolationError

if TYPE_CHECKING:
    from .providers import Fit


@dataclass(frozen=True)
class Reply:
    value: Any
    response: Any  # the SDK's own response object
    attempts: int = 1
    problems: tuple[ViolationError, ...] = field(default=())  # of the attempts before


def ask(fit: Fit, client: Any, *, attempts: int = 2, **request: Any) -> Reply:
    """Ask until a reply fits, at most ``attempts`` times.

    ``client`` is an ``openai.OpenAI`` or ``anthropic.Anthropic`` object; the rest
    is what you would pass to ``responses.create`` or ``messages.create``.  Every
    attempt is a request you pay for.

    Raises ``ViolationError`` if no attempt fits, ``TruncatedError`` (with what
    there is) if the reply hits a limit, and ``RefusedError``.  Those two are not
    tried again, because the same request would most likely end the same way.
    """
    if attempts < 1:
        raise ValueError("attempts must be at least 1")
    events = _openai if fit.provider.name == "openai" else _anthropic
    problems: list[ViolationError] = []
    while True:
        try:
            stream = events(client, _prepare(fit, request, problems))
            value, response = _read(fit, stream, patient=bool(request.get("tools")))
            return Reply(value, response, len(problems) + 1, tuple(problems))
        except ViolationError as problem:
            problems.append(problem)
            if len(problems) == attempts:
                raise


Event = tuple[str, Any]


def _read(fit: Fit, stream: Iterator[Event], patient: bool) -> tuple[Any, Any]:
    """Follow one reply.  Leaving early closes the stream."""
    reader = fit.reader()
    problem: ViolationError | None = None
    response = None
    try:
        for kind, data in stream:
            if kind == "start":  # only the last text of a response is the answer
                reader, problem = fit.reader(), None
            elif kind == "text" and problem is None:
                try:
                    reader.feed(data)
                except ViolationError as error:
                    problem = error
                    # Prose instead of JSON may be a refusal, which the end will tell.
                    if not patient and reader.text.lstrip().startswith("{"):
                        break
            elif kind == "refused":
                raise RefusedError(data)
            elif kind == "cut":
                raise TruncatedError(data, None if problem else reader.partial())
            elif kind == "unmatched":
                raise ViolationError("$", data)
            elif kind == "failed":
                raise GrammaskError(data)
            elif kind == "done":
                response = data
        if problem is None:
            return reader.finish(), response
    except ViolationError as error:
        problem = error
    finally:
        stream.close()  # type: ignore[attr-defined]
    problem.reply = reader.text
    raise problem


def _prepare(fit: Fit, request: dict[str, Any], problems: list[ViolationError]) -> dict[str, Any]:
    """The request with the schema in it, and with what went wrong before."""
    ours = fit.request()
    ((option, setting),) = ours.items()
    out = {**request, option: {**(request.get(option) or {}), **setting}}
    said = [p for p in problems if p.reply]
    if said:
        where = "input" if option == "text" else "messages"
        turns = out[where]
        turns = [{"role": "user", "content": turns}] if isinstance(turns, str) else list(turns)
        out[where] = [*turns, {"role": "user", "content": _feedback(said)}]
    return out


def _feedback(problems: list[ViolationError]) -> str:
    parts = ["An earlier reply to this request was discarded because it broke a rule."]
    for problem in problems:
        parts.append(f"Reply, up to the mistake:\n{problem.reply[-2000:]}\n\nMistake: {problem}")
    parts.append("Answer the request again from the beginning, and keep to these rules.")
    return "\n\n".join(parts)


# ------------------------------------------------------------ the two dialects


def _openai(client: Any, request: dict[str, Any]) -> Iterator[Event]:
    """Events of the Responses API."""
    with client.responses.create(**request, stream=True) as stream:
        part = None
        refusal = ""
        for event in stream:
            if event.type == "response.output_text.delta":
                if part != (part := (event.output_index, event.content_index)):
                    yield "start", None
                yield "text", event.delta
            elif event.type == "response.refusal.delta":
                refusal += event.delta
            elif event.type == "response.completed":
                yield ("refused", refusal) if refusal else ("done", event.response)
            elif event.type == "response.incomplete":
                details = event.response.incomplete_details
                reason = (details and details.reason) or "incomplete"
                yield ("refused" if reason == "content_filter" else "cut"), reason
            elif event.type == "response.failed":
                error = event.response.error
                yield "failed", error.message if error else "the response failed"
            elif event.type == "error":
                yield "failed", event.message


def _anthropic(client: Any, request: dict[str, Any]) -> Iterator[Event]:
    """Events of the Messages API."""
    beta = "betas" in request or "fallbacks" in request
    messages = client.beta.messages if beta else client.messages
    with messages.stream(**request) as stream:
        resumed = False
        for event in stream:
            if event.type == "content_block_start":
                # After a "fallback" block another model goes on with the same text.
                if event.content_block.type == "text" and not resumed:
                    yield "start", None
                resumed = event.content_block.type == "fallback"
            elif event.type == "content_block_delta" and event.delta.type == "text_delta":
                yield "text", event.delta.text
        message = stream.get_final_message()
    reason = message.stop_reason
    if reason in ("end_turn", "stop_sequence"):
        yield "done", message
    elif reason == "refusal":
        details = message.stop_details
        yield "refused", (details and details.explanation) or "refusal"
    elif reason in ("max_tokens", "model_context_window_exceeded"):
        yield "cut", reason
    elif reason == "schema_enforcement_failed":
        yield "unmatched", "the API could not make the reply match the schema"
    else:
        yield "failed", f"the reply stopped with {reason!r}, which ask() does not handle"
