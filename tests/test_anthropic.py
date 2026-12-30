"""The Anthropic adapter against a stand-in API on this machine that streams scripted replies, as the real one does."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agent_harness import HarnessError
from agent_harness.adapters.anthropic import AnthropicClient
from agent_harness.types import Message, ToolSpec

TOOL = ToolSpec("run", "Run a command", {"type": "object", "properties": {"command": {"type": "string"}}}, lambda command: "")
THINKING = {"type": "thinking", "thinking": "", "signature": "sig-1"}
CALL = {"type": "tool_use", "id": "t1", "name": "run", "input": {"command": "ls"}}


@pytest.fixture
def api(monkeypatch):
    """Script `api.reply(...)`, call the client, then read `api.requests`. The last reply repeats."""

    class Api:
        def __init__(self):
            self.requests: list[dict] = []
            self.keys: list[str] = []
            self.replies: list[tuple[list[dict], str]] = []

        def reply(self, *blocks, stop_reason="end_turn", usage=None, stop_details=None, lost=""):
            """`lost` ends the reply early: "dropped" in the middle of the HTTP response, or "closed" tidily."""
            start = {"id": "m", "type": "message", "role": "assistant", "model": "m", "content": [], "stop_reason": None,
                     "stop_sequence": None, "usage": {"input_tokens": 7, "output_tokens": 1, **(usage or {})}}
            events = [{"type": "message_start", "message": start}]
            for index, block in enumerate(blocks):
                empty, delta = {
                    "text": lambda b: ({**b, "text": ""}, {"type": "text_delta", "text": b["text"]}),
                    "thinking": lambda b: ({**b, "signature": ""}, {"type": "signature_delta", "signature": b["signature"]}),
                    "tool_use": lambda b: ({**b, "input": {}}, {"type": "input_json_delta", "partial_json": json.dumps(b["input"])}),
                }[block["type"]](block)
                events += [
                    {"type": "content_block_start", "index": index, "content_block": empty},
                    {"type": "content_block_delta", "index": index, "delta": delta},
                    {"type": "content_block_stop", "index": index},
                ]
            if not lost:
                events += [
                    {"type": "message_delta", "usage": {"output_tokens": 3},
                     "delta": {"stop_reason": stop_reason, "stop_sequence": None, "stop_details": stop_details}},
                    {"type": "message_stop"},
                ]
            self.replies.append((events, lost))

    fake = Api()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            # Which header carries an API key differs between SDK versions.
            fake.keys.append(self.headers["x-api-key"] or self.headers["authorization"].removeprefix("Bearer "))
            fake.requests.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            events, lost = fake.replies.pop(0) if len(fake.replies) > 1 else fake.replies[0]
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("transfer-encoding", "chunked")
            self.end_headers()
            for event in events:
                data = f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            if lost != "dropped":
                self.wfile.write(b"0\r\n\r\n")
            self.close_connection = True

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    yield fake
    server.shutdown()
    server.server_close()


def ask(*messages: Message, tools=(TOOL,)):
    return AnthropicClient("m").complete("system", [Message("user", "hi"), *messages], list(tools))


def test_a_reply_is_streamed_with_room_for_a_large_file(api):
    api.reply({"type": "text", "text": "ok"}, CALL, stop_reason="tool_use")

    response = ask()

    assert (response.message.text, response.message.tool_calls[0].args) == ("ok", {"command": "ls"})
    assert response.truncated is False
    assert api.requests[0]["stream"] is True
    assert api.requests[0]["max_tokens"] >= 64_000


def test_thinking_goes_back_unchanged_with_the_turn_it_belongs_to(api):
    api.reply(THINKING, {"type": "text", "text": "looking"}, CALL, stop_reason="tool_use")
    first = ask().message

    ask(first, Message("tool", "a.py", tool_call_id="t1"))

    assert api.requests[1]["messages"][1] == {"role": "assistant", "content": [THINKING, {"type": "text", "text": "looking"}, CALL]}


@pytest.mark.parametrize("stop_reason", ["max_tokens", "model_context_window_exceeded"])
def test_a_reply_that_hit_an_output_limit_is_marked_as_cut_off(api, stop_reason):
    api.reply({"type": "text", "text": "half a sent"}, stop_reason=stop_reason)

    assert ask().truncated is True


def test_a_refusal_stops_the_run_and_says_why(api):
    api.reply(stop_reason="refusal", stop_details={"type": "refusal", "category": "cyber", "explanation": "looks like an exploit"})

    with pytest.raises(HarnessError, match=r"anthropic:m declined.*cyber.*looks like an exploit"):
        ask()


@pytest.mark.parametrize("lost", ["dropped", "closed"])
def test_a_reply_lost_on_the_way_is_asked_for_again(api, lost):
    api.reply({"type": "text", "text": "half"}, lost=lost)
    api.reply({"type": "text", "text": "whole"})

    assert ask().message.text == "whole"
    assert api.requests[0] == api.requests[1]


@pytest.mark.parametrize("lost", ["dropped", "closed"])
def test_replies_that_keep_getting_lost_stop_the_run_with_a_message(api, lost):
    api.reply({"type": "text", "text": "half"}, lost=lost)

    with pytest.raises(HarnessError, match="the call to anthropic:m failed"):
        ask()
    assert len(api.requests) == 3


def test_the_conversation_is_cached_and_cached_tokens_still_count_as_input(api):
    api.reply({"type": "text", "text": "ok"}, usage={"cache_creation_input_tokens": 20, "cache_read_input_tokens": 100})

    response = ask()

    assert api.requests[0]["cache_control"] == {"type": "ephemeral"}
    assert (response.input_tokens, response.cached_tokens, response.cache_write_tokens) == (127, 100, 20)


def test_a_one_off_call_without_tools_does_not_pay_to_write_a_cache(api):
    api.reply({"type": "text", "text": "a summary"})

    ask(tools=())

    assert "cache_control" not in api.requests[0]


def test_effort_is_sent_only_for_a_client_that_was_given_one(api):
    api.reply({"type": "text", "text": "ok"})

    AnthropicClient("m", effort="high").complete("system", [Message("user", "hi")], [])
    AnthropicClient("m").complete("system", [Message("user", "hi")], [])

    assert api.requests[0]["output_config"] == {"effort": "high"}
    assert "output_config" not in api.requests[1]


def test_a_key_passed_in_is_used_and_the_environment_is_not_needed(api, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    api.reply({"type": "text", "text": "ok"})

    AnthropicClient("m", api_key="run-key").complete("system", [Message("user", "hi")], [])

    assert api.keys == ["run-key"]
