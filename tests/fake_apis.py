"""A local server that speaks the streaming formats of both APIs.

Tests point the official SDKs at it, so that everything but the model is real.
"""

import json
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeApi:
    def __init__(self):
        self.replies: list = []  # what to answer, one list of events per request
        self.requests: list = []  # what was asked: (path, headers, body)
        self.sent: list[int] = []  # how many events went out before the client left
        self.idle = threading.Event()


def handler_for(api: FakeApi):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            api.requests.append((self.path, dict(self.headers), body))
            events = api.replies.pop(0)
            if isinstance(events, int):  # an HTTP error
                payload = json.dumps({"type": "error", "error": {"message": "no", "type": "x"}})
                self.send_response(events)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload.encode())
                return
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            api.sent.append(0)
            slot = len(api.sent) - 1
            try:
                for event in events:
                    if event["type"] == "slow":  # from here on, one event at a time
                        time.sleep(0.02)
                        continue
                    line = f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
                    self.wfile.write(line.encode())
                    self.wfile.flush()
                    api.sent[slot] += 1
            except (BrokenPipeError, ConnectionResetError):
                pass  # the client hung up
            finally:
                api.idle.set()

    return Handler


@contextmanager
def serve():
    api = FakeApi()
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(api))
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    api.url = f"http://127.0.0.1:{server.server_port}"
    try:
        yield api
    finally:
        server.shutdown()
        server.server_close()


def slices(text: str, size: int = 7) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


def openai_events(text="", *, refusal="", end="response.completed", reason=None, error=None):
    """The events of one Responses API stream."""
    status = end.removeprefix("response.")
    response = {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "model": "fake",
        "output": [],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "status": status,
        "incomplete_details": {"reason": reason} if reason else None,
        "error": {"code": "server_error", "message": error} if error else None,
    }
    where = {"item_id": "msg_1", "output_index": 1, "content_index": 0}
    events = [{"type": "response.created", "response": {**response, "status": "in_progress"}}]
    for piece in slices(text):
        delta = {"type": "response.output_text.delta", "delta": piece, "logprobs": [], **where}
        events += [delta, {"type": "slow"}]
    for piece in slices(refusal):
        events.append({"type": "response.refusal.delta", "delta": piece, **where})
    events.append({"type": end, "response": response})
    return numbered(events)


def numbered(events):
    return [{**event, "sequence_number": i} for i, event in enumerate(events)]


def anthropic_events(*blocks, stop="end_turn", details=None):
    """The events of one Messages API stream.  A block is its text, or a whole block."""
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "fake",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    events = [{"type": "message_start", "message": message}]
    for i, block in enumerate(blocks):
        text = block if isinstance(block, str) else None
        start = {"type": "text", "text": ""} if text is not None else block
        events.append({"type": "content_block_start", "index": i, "content_block": start})
        for piece in slices(text or ""):
            delta = {"type": "text_delta", "text": piece}
            events += [
                {"type": "content_block_delta", "index": i, "delta": delta},
                {"type": "slow"},
            ]
        events.append({"type": "content_block_stop", "index": i})
    delta = {"stop_reason": stop, "stop_sequence": None, "stop_details": details}
    events.append({"type": "message_delta", "delta": delta, "usage": {"output_tokens": 9}})
    return [*events, {"type": "message_stop"}]
