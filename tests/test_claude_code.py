from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from agentreplay import claude_code as cc


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTREPLAY_HOME", str(tmp_path / "ar"))
    monkeypatch.setenv("AGENTREPLAY_API_KEY", "ar_testkey_0123456789abcdef")
    monkeypatch.setenv("AGENTREPLAY_ENDPOINT", "http://ingest.test")
    monkeypatch.delenv("AGENTREPLAY_CC_RECORD_PROMPTS", raising=False)
    monkeypatch.delenv("AGENTREPLAY_DISABLED", raising=False)


def _client(sent, status=200):
    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        if status == "down":
            raise httpx.ConnectError("down")
        return httpx.Response(status, json={})

    return httpx.Client(transport=httpx.MockTransport(handler))


def _fire(client, **event):
    event.setdefault("session_id", "sess-1")
    assert cc.handle_hook(json.dumps(event), client=client) == 0


def test_session_flow_builds_parented_spans():
    sent = []
    c = _client(sent)
    _fire(c, hook_event_name="SessionStart", source="startup", cwd="/x")
    _fire(c, hook_event_name="UserPromptSubmit", prompt="fix the bug")
    _fire(c, hook_event_name="PreToolUse", tool_name="Bash", tool_use_id="t1")
    _fire(c, hook_event_name="PostToolUse", tool_name="Bash", tool_use_id="t1",
          tool_input={"command": "ls"}, tool_response={"stdout": "a b"})
    spans = [s for body in sent for s in body["spans"]]
    by = {s["name"]: s for s in spans}
    assert {"claude_code.session", "user_prompt", "Bash"} <= set(by)
    assert by["Bash"]["type"] == "tool"
    assert by["Bash"]["parent_id"] == by["user_prompt"]["id"]
    assert by["user_prompt"]["parent_id"] == by["claude_code.session"]["id"]
    assert len({s["run_id"] for s in spans}) == 1
    assert sent[0]["framework"] == "claude-code"


def test_secrets_scrubbed_before_leaving_machine():
    sent = []
    c = _client(sent)
    _fire(c, hook_event_name="PostToolUse", tool_name="Read", tool_use_id="t2",
          tool_input={"file_path": ".env", "password": "hunter2hunter2"},
          tool_response={"content": "OPENAI=sk-abcdefghijklmnopqrstuv\nAWS=AKIAABCDEFGHIJKLMNOP\napi_key = abcd1234efgh5678\n"
                                    "-----BEGIN RSA PRIVATE KEY-----\nMIIE\n-----END RSA PRIVATE KEY-----"})
    blob = json.dumps(sent)
    for leaked in ("sk-abcdefghijklmnopqrstuv", "AKIAABCDEFGHIJKLMNOP", "abcd1234efgh5678", "MIIE", "hunter2hunter2"):
        assert leaked not in blob
    assert "[REDACTED]" in blob


def test_huge_output_truncated():
    sent = []
    _fire(_client(sent), hook_event_name="PostToolUse", tool_name="Bash", tool_use_id="t3",
          tool_input={"command": "cat big"}, tool_response={"stdout": "x" * 100_000})
    out = sent[0]["spans"][0]["output"]["stdout"]
    assert len(out) < 21_000 and "truncated" in out


def test_failure_event_sets_error():
    sent = []
    _fire(_client(sent), hook_event_name="PostToolUseFailure", tool_name="Bash", tool_use_id="t4",
          tool_input={"command": "false"}, error="exit 1")
    assert sent[0]["spans"][0]["error"]["message"] == "exit 1"


def test_prompt_recording_can_be_disabled(monkeypatch):
    monkeypatch.setenv("AGENTREPLAY_CC_RECORD_PROMPTS", "0")
    sent = []
    _fire(_client(sent), hook_event_name="UserPromptSubmit", prompt="my secret plan")
    assert "my secret plan" not in json.dumps(sent)


def test_unreachable_ingest_spools_then_retries():
    down, up = [], []
    _fire(_client(down, "down"), hook_event_name="UserPromptSubmit", prompt="one")
    assert cc._spool_path().exists()
    _fire(_client(up), hook_event_name="UserPromptSubmit", prompt="two")
    names = [s["input"]["prompt"] for body in up for s in body["spans"]]
    assert names == ["one", "two"]
    assert not cc._spool_path().exists()


def test_spool_drain_preserves_entries_beyond_batch_limit():
    queued = [{"id": str(i)} for i in range(1002)]
    path = cc._spool_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(span) + "\n" for span in queued))

    assert cc._drain_spool() == queued[:1000]
    assert [json.loads(line) for line in path.read_text().splitlines()] == queued[1000:]

    assert cc._drain_spool() == queued[1000:]
    assert not path.exists()


def test_4xx_is_dropped_not_spooled():
    _fire(_client([], 401), hook_event_name="UserPromptSubmit", prompt="x")
    assert not cc._spool_path().exists()


def test_hook_never_raises_on_garbage_or_missing_key(monkeypatch):
    assert cc.handle_hook("not json") == 0
    assert cc.handle_hook("[]") == 0
    monkeypatch.delenv("AGENTREPLAY_API_KEY")
    assert cc.handle_hook(json.dumps({"session_id": "s", "hook_event_name": "Stop"})) == 0


def test_install_is_idempotent_and_preserves_existing(tmp_path):
    path = tmp_path / ".claude" / "settings.local.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"permissions": {"allow": ["Bash(ls)"]},
                                "hooks": {"PostToolUse": [{"matcher": "Edit", "hooks": [{"type": "command", "command": "mine"}]}]}}))
    added = cc.install_hooks(path)
    assert "PostToolUse" in added
    assert cc.install_hooks(path) == []
    data = json.loads(path.read_text())
    assert data["permissions"] == {"allow": ["Bash(ls)"]}
    assert len(data["hooks"]["PostToolUse"]) == 2
    cc.uninstall_hooks(path)
    data = json.loads(path.read_text())
    assert data["hooks"]["PostToolUse"][0]["hooks"][0]["command"] == "mine"
    assert "SessionStart" not in data["hooks"]


def test_install_refuses_to_clobber_invalid_json(tmp_path):
    path = tmp_path / "s.json"
    path.write_text("{ not json")
    with pytest.raises(ValueError):
        cc.install_hooks(path)
    assert path.read_text() == "{ not json"


def test_transcript_import_pairs_tool_use_with_result_and_is_deterministic():
    lines = [
        json.dumps({"type": "user", "sessionId": "S", "timestamp": "2026-01-01T00:00:00Z", "cwd": "/p",
                    "message": {"role": "user", "content": "do it"}}),
        json.dumps({"type": "assistant", "sessionId": "S", "timestamp": "2026-01-01T00:00:01Z",
                    "message": {"id": "m1", "model": "claude-x", "usage": {"input_tokens": 3},
                                "content": [{"type": "text", "text": "ok"},
                                            {"type": "tool_use", "id": "tu1", "name": "Bash", "input": {"command": "ls"}}]}}),
        json.dumps({"type": "user", "sessionId": "S", "timestamp": "2026-01-01T00:00:03Z",
                    "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu1",
                                                              "content": "file token=abcdefgh12345678", "is_error": True}]}}),
        "garbage line",
    ]
    spans = cc.transcript_to_spans(lines)
    again = cc.transcript_to_spans(lines)
    assert [s["id"] for s in spans] == [s["id"] for s in again]
    tool = next(s for s in spans if s["type"] == "tool")
    assert tool["error"] and "abcdefgh12345678" not in json.dumps(tool)
    assert tool["duration_ms"] == pytest.approx(2000)
    assert tool["parent_id"] == next(s["id"] for s in spans if s["name"] == "user_prompt")
    assert any(s["type"] == "llm" for s in spans)


def test_import_reports_server_rejection(tmp_path):
    f = tmp_path / "t.jsonl"
    f.write_text(json.dumps({"type": "user", "sessionId": "S", "message": {"role": "user", "content": "hi"}}))
    with pytest.raises(RuntimeError, match="401"):
        cc.import_transcript(f, endpoint="http://x", api_key="k", client=_client([], 401))


_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "claude_code"


def test_hook_session_fixture_golden():
    events = json.loads((_FIXTURES / "hook_session.json").read_text())
    sent = []
    client = _client(sent)
    for event in events:
        assert cc.handle_hook(json.dumps(event), client=client) == 0

    spans = [s for body in sent for s in body["spans"]]
    assert [s["name"] for s in spans] == [
        "claude_code.session",
        "user_prompt",
        "Bash",
        "mcp__repo__lookup",
        "Edit",
        "claude_code.turn_end",
        "claude_code.turn_end",
    ]
    assert len({s["id"] for s in spans}) == len(spans)
    assert len({s["run_id"] for s in spans}) == 1

    by_name = {s["name"]: s for s in spans}
    assert by_name["claude_code.session"]["input"]["agent_type"] == "main"
    assert by_name["mcp__repo__lookup"]["error"] == {
        "type": "ToolError",
        "message": "record 42 missing",
    }
    assert by_name["Edit"]["error"] == {
        "type": "ToolInterrupt",
        "message": "user interrupted edit",
    }
    stops = [s for s in spans if s["name"] == "claude_code.turn_end"]
    assert [s["input"]["stop_hook_active"] for s in stops] == [True, False]
    assert stops[1]["output"] == {
        "last_assistant_message": "Tests passed; lookup returned missing record 42."
    }


def test_transcript_fixture_golden():
    lines = (_FIXTURES / "transcript.jsonl").read_text().splitlines()
    spans = cc.transcript_to_spans(lines)

    assert len({s["id"] for s in spans}) == len(spans)
    assert [s["name"] for s in spans] == [
        "claude_code.session",
        "user_prompt",
        "claude_code.assistant_message",
        "Bash",
        "claude_code.assistant_message",
    ]
    session_span = spans[0]
    assert session_span["started_at"].startswith("2026-03-01T10:00:01")
    llms = [s for s in spans if s["type"] == "llm"]
    assert llms[0]["output"] == {
        "text": "Running tests now.",
        "usage": {"input_tokens": 10, "output_tokens": 18},
        "model": "claude-sonnet-4-6",
    }
    tool = next(s for s in spans if s["type"] == "tool")
    assert tool["error"] == {"type": "ToolError", "message": "1 failed in 1.2s"}
    assert tool["duration_ms"] == pytest.approx(2500)


def test_send_spans_chunks_backlog_and_respools_failed_tail():
    backlog = [{"id": f"b-{i}", "run_id": "r1"} for i in range(1000)]
    path = cc._spool_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(s) + "\n" for s in backlog))

    new_spans = [{"id": "n-1", "run_id": "r1"}, {"id": "n-2", "run_id": "r1"}]
    sent_sizes = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent_sizes.append(len(body["spans"]))
        if len(sent_sizes) == 2:
            return httpx.Response(503, json={})
        return httpx.Response(202, json={"accepted": len(body["spans"])})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert cc.send_spans(new_spans, endpoint="http://ingest.test", api_key="k", client=client) is False
    assert sent_sizes == [1000, 2]
    assert [json.loads(line)["id"] for line in path.read_text().splitlines()] == ["n-1", "n-2"]


def test_scrubs_extended_secrets_and_compound_keys_without_touching_usage():
    payload = {
        "OPENAI_API_KEY": "secret-val",
        "headers": {"X-Api-Key": "header-secret"},
        "usage": {"input_tokens": 120, "output_tokens": 45},
        "stdout": (
            "stripe=sk_live_abcdefghijklmnopqrstuv "
            "aws=ASIAABCDEFGHIJKLMNOP "
            "jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTYifQ.sig12345678 "
            "db=postgres://admin:supersecret@db.internal:5432/app"
        ),
    }
    cleaned = cc.scrub(payload)
    blob = json.dumps(cleaned)
    for leaked in (
        "secret-val",
        "header-secret",
        "sk_live_abcdefghijklmnopqrstuv",
        "ASIAABCDEFGHIJKLMNOP",
        "eyJhbGciOiJIUzI1NiJ9",
        "supersecret",
    ):
        assert leaked not in blob
    assert cleaned["usage"] == {"input_tokens": 120, "output_tokens": 45}
    assert "postgres://admin:[REDACTED]@db.internal:5432/app" in cleaned["stdout"]


def test_stop_respects_record_prompts_flag(monkeypatch):
    monkeypatch.setenv("AGENTREPLAY_CC_RECORD_PROMPTS", "0")
    sent = []
    _fire(_client(sent), hook_event_name="Stop", last_assistant_message="sensitive summary")
    assert "sensitive summary" not in json.dumps(sent)
    assert sent[0]["spans"][0]["output"] == {"last_assistant_message": "[not recorded]"}


def test_install_and_uninstall_tolerate_null_hooks(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"hooks": None}))
    added = cc.install_hooks(path)
    assert set(added) == set(cc.HOOK_EVENTS)
    data = json.loads(path.read_text())
    assert isinstance(data["hooks"], dict)

    path.write_text(json.dumps({"hooks": None}))
    assert cc.uninstall_hooks(path) == []
