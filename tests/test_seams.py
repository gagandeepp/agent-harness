import pytest

from google.genai import types as genai_types

from factory.adapters import anthropic, gemini, openai_compat
from factory.model import make_client
from factory.sandbox import LocalSandbox
from factory.tools import ToolError, build_tools
from factory.types import Message, ToolCall

CONVERSATION = [
    Message("user", "fix it"),
    Message("assistant", "looking", (ToolCall("c1", "read_file", {"path": "a.py"}), ToolCall("c2", "run", {"command": "ls"}))),
    Message("tool", "contents", tool_call_id="c1"),
    Message("tool", "exit code 0", tool_call_id="c2"),
]


def test_openai_payload_and_response_round_trip():
    payload = openai_compat.to_payload("m", "sys", CONVERSATION, [])

    roles = [m["role"] for m in payload["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "tool"]
    assert payload["messages"][2]["tool_calls"][0]["function"] == {"name": "read_file", "arguments": '{"path": "a.py"}'}
    assert payload["messages"][3] == {"role": "tool", "tool_call_id": "c1", "content": "contents"}

    response = openai_compat.parse_response({
        "choices": [{"message": {"content": None, "tool_calls": [
            {"id": "c9", "type": "function", "function": {"name": "run", "arguments": '{"command": "ls"}'}}
        ]}}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3},
    })
    assert response.message.tool_calls == (ToolCall("c9", "run", {"command": "ls"}),)
    assert (response.input_tokens, response.output_tokens) == (7, 3)


def test_anthropic_payload_merges_tool_results_into_one_user_turn():
    payload = anthropic.to_payload("m", "sys", CONVERSATION, [])

    assert payload["system"] == "sys"
    assert [m["role"] for m in payload["messages"]] == ["user", "assistant", "user"]
    assert [b["type"] for b in payload["messages"][1]["content"]] == ["text", "tool_use", "tool_use"]
    assert [b["tool_use_id"] for b in payload["messages"][2]["content"]] == ["c1", "c2"]

    response = anthropic.parse_response({
        "content": [{"type": "text", "text": "ok"}, {"type": "tool_use", "id": "t1", "name": "run", "input": {"command": "ls"}}],
        "usage": {"input_tokens": 7, "output_tokens": 3},
    })
    assert response.message.text == "ok"
    assert response.message.tool_calls == (ToolCall("t1", "run", {"command": "ls"}),)


def test_gemini_contents_answer_by_function_name_in_one_user_turn():
    contents = gemini.to_contents(CONVERSATION)

    assert [c.role for c in contents] == ["user", "model", "user"]
    assert contents[1].parts[0].text == "looking"
    assert [p.function_call.name for p in contents[1].parts[1:]] == ["read_file", "run"]
    answers = [p.function_response for p in contents[2].parts]
    assert [(a.id, a.name, a.response) for a in answers] == [
        ("c1", "read_file", {"result": "contents"}),
        ("c2", "run", {"result": "exit code 0"}),
    ]


def test_gemini_response_keeps_the_thought_signature_for_replay():
    response = gemini.parse_response(genai_types.GenerateContentResponse(
        candidates=[genai_types.Candidate(content=genai_types.Content(role="model", parts=[
            genai_types.Part(text="planning", thought=True),
            genai_types.Part(text="ok"),
            genai_types.Part(
                function_call=genai_types.FunctionCall(name="run", args={"command": "ls"}),
                thought_signature=b"sig",
            ),
        ]))],
        usage_metadata=genai_types.GenerateContentResponseUsageMetadata(
            prompt_token_count=7, candidates_token_count=3, thoughts_token_count=2
        ),
    ))

    assert response.message.text == "ok"
    (call,) = response.message.tool_calls
    assert (call.name, call.args, call.extra) == ("run", {"command": "ls"}, b"sig")
    assert call.id  # Gemini sent none, so one is made up for the loop to pair on
    assert (response.input_tokens, response.output_tokens) == (7, 5)

    replayed = gemini.to_contents([response.message])[0].parts[-1]
    assert replayed.thought_signature == b"sig"


def test_gemini_response_without_content_fails_loudly():
    with pytest.raises(RuntimeError, match="no content"):
        gemini.parse_response(genai_types.GenerateContentResponse(candidates=[]))


@pytest.mark.parametrize(("spec", "key"), [
    ("anthropic:m", "ANTHROPIC_API_KEY"),
    ("openai:m", "OPENAI_API_KEY"),
    ("gemini:m", "GEMINI_API_KEY"),
])
def test_make_client_builds_each_provider_from_its_key(monkeypatch, spec, key):
    monkeypatch.setenv(key, "test-key")

    assert make_client(spec).model == "m"


def test_make_client_names_the_providers_it_knows():
    with pytest.raises(ValueError, match="gemini"):
        make_client("nope:m")


@pytest.mark.parametrize("path", ["../outside.txt", "/etc/passwd", ".git/hooks/pre-commit", "sub/../.git/config"])
def test_file_tools_refuse_paths_outside_the_checkout_and_inside_dot_git(tmp_path, path):
    (tmp_path / "repo" / ".git" / "hooks").mkdir(parents=True)
    root = tmp_path / "repo"
    write_file = next(t for t in build_tools(root, LocalSandbox(root), tmp_path / "notes.md") if t.name == "write_file")

    with pytest.raises(ToolError):
        write_file.run(path=path, content="x")
