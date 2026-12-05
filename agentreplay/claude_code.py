"""Record Claude Code sessions: every prompt and tool call becomes a run + spans.

Claude Code is a separate process, so the in-process SDK patching can't see
it. Instead it exposes *hooks*: commands run on each event with the event JSON
on stdin. `agentreplay claude-code install` registers this module as the
handler; each event is turned into a span and POSTed to the ingest API.

    agentreplay claude-code install        # writes hooks into .claude/settings.local.json
    agentreplay claude-code import <transcript.jsonl>   # backfill a past session

One Claude Code session == one run (run_id is derived from the session id, so
re-importing or retrying never duplicates). Prompts are `node` spans; each tool
call is a `tool` span parented to the prompt that triggered it.

What this is and isn't:
  * It's a recording + inspection trail (viewer, failure classification). It is
    NOT strictly replayable: Claude Code's own model requests aren't exposed.
  * Tool results routinely contain file contents and command output, so
    everything is scrubbed *before it leaves the machine*: sensitive dict keys
    are masked and secret-shaped strings (API keys, tokens, private keys) are
    redacted from free text. Set AGENTREPLAY_CC_RECORD_PROMPTS=0 to drop prompt
    text too. This is best-effort pattern matching, not a guarantee.
  * A hook must never slow down or break Claude Code: every failure is
    swallowed, network calls have a short timeout, and unsent spans are spooled
    to disk and retried on the next event.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import httpx

from .config import DEFAULT_ENDPOINT
from .fingerprint import compute_fingerprint
from .redaction import redact_fields

HOOK_COMMAND = "agentreplay claude-code hook"
HOOK_EVENTS = (
    "SessionStart",
    "UserPromptSubmit",
    "PreToolUse",
    "PostToolUse",
    "PostToolUseFailure",
    "Stop",
)
FRAMEWORK = "claude-code"
_NS = uuid.UUID("5d1d7f55-0a6e-4f4e-9d0a-0c1a0de0c0de")
MAX_STR = 20_000
SPOOL_MAX_BYTES = 5_000_000
SEND_TIMEOUT_S = 3.0

_SECRET_PATTERNS = [
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}"),
    re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}"),
    re.compile(r"\bar_[A-Za-z0-9_\-]{16,}"),
    re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=\-]{16,}"),
    re.compile(r"(?i)\b((?:api[_-]?key|secret|token|password|passwd)\s*[=:]\s*)['\"]?[^\s'\"]{8,}"),
]
_REDACTED = "[REDACTED]"
_mask_keys = redact_fields()


def scrub_text(text: str) -> str:
    for pattern in _SECRET_PATTERNS:
        if pattern.groups:
            text = pattern.sub(lambda m: m.group(1) + _REDACTED, text)
        else:
            text = pattern.sub(_REDACTED, text)
    if len(text) > MAX_STR:
        text = text[:MAX_STR] + f"... [truncated {len(text) - MAX_STR} chars]"
    return text


def scrub(value: Any) -> Any:
    if isinstance(value, str):
        return scrub_text(value)
    if isinstance(value, dict):
        masked = _mask_keys(value)
        return {k: scrub(v) for k, v in masked.items()}
    if isinstance(value, (list, tuple)):
        return [scrub(v) for v in value]
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return scrub_text(str(value))


# ---------------------------------------------------------------- state / spool


def state_dir() -> Path:
    base = os.environ.get("AGENTREPLAY_HOME") or str(Path.home() / ".agentreplay")
    path = Path(base) / "claude-code"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _session_file(session_id: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", session_id)[:100]
    return state_dir() / f"{safe}.json"


def _load_state(session_id: str) -> Dict[str, Any]:
    try:
        return json.loads(_session_file(session_id).read_text())
    except (OSError, ValueError):
        return {}


def _save_state(session_id: str, state: Dict[str, Any]) -> None:
    # keep the file bounded: only unmatched PreToolUse timestamps are needed
    starts = state.get("starts", {})
    if len(starts) > 200:
        state["starts"] = dict(list(starts.items())[-100:])
    try:
        _session_file(session_id).write_text(json.dumps(state))
    except OSError:
        pass


# ------------------------------------------------------------------- span build


def run_id_for(session_id: str) -> str:
    return str(uuid.uuid5(_NS, f"run:{session_id}"))


def _span_id(session_id: str, key: str) -> str:
    return str(uuid.uuid5(_NS, f"span:{session_id}:{key}"))


def _span(
    *,
    session_id: str,
    key: str,
    span_type: str,
    name: str,
    input: Dict[str, Any],
    output: Any = None,
    error: Optional[dict] = None,
    parent_id: Optional[str] = None,
    started_at: Optional[datetime] = None,
    duration_ms: float = 0.0,
) -> Dict[str, Any]:
    clean_input = scrub(input)
    return {
        "id": _span_id(session_id, key),
        "run_id": run_id_for(session_id),
        "parent_id": parent_id,
        "type": span_type,
        "name": name,
        "input": clean_input,
        "output": scrub(output),
        "error": error,
        "started_at": (started_at or datetime.now(timezone.utc)).isoformat(),
        "duration_ms": duration_ms,
        "fingerprint": compute_fingerprint({"tool": name, "input": clean_input}),
    }


def _record_prompts() -> bool:
    return os.environ.get("AGENTREPLAY_CC_RECORD_PROMPTS", "1").lower() not in ("0", "false", "no")


def event_to_spans(event: Dict[str, Any], state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Map one hook event to zero or more spans; mutates `state` (per-session memory)."""
    session_id = str(event.get("session_id") or "")
    if not session_id:
        return []
    name = event.get("hook_event_name") or ""
    now = datetime.now(timezone.utc)

    if name == "SessionStart":
        return [
            _span(
                session_id=session_id,
                key="session",
                span_type="node",
                name="claude_code.session",
                input={"source": event.get("source"), "cwd": event.get("cwd"), "model": event.get("model")},
                started_at=now,
            )
        ]

    if name == "UserPromptSubmit":
        n = int(state.get("prompts", 0)) + 1
        state["prompts"] = n
        span = _span(
            session_id=session_id,
            key=f"prompt:{n}",
            span_type="node",
            name="user_prompt",
            input={"prompt": event.get("prompt", "") if _record_prompts() else "[not recorded]", "n": n},
            parent_id=_span_id(session_id, "session"),
            started_at=now,
        )
        state["current_prompt"] = span["id"]
        return [span]

    if name == "PreToolUse":
        tool_use_id = event.get("tool_use_id")
        if tool_use_id:
            state.setdefault("starts", {})[tool_use_id] = time.time()
        return []

    if name in ("PostToolUse", "PostToolUseFailure"):
        tool_name = event.get("tool_name") or "unknown_tool"
        tool_use_id = event.get("tool_use_id")
        started = state.get("starts", {}).pop(tool_use_id, None) if tool_use_id else None
        duration_ms = max(0.0, (time.time() - started) * 1000) if started else 0.0
        started_at = datetime.fromtimestamp(started, tz=timezone.utc) if started else now
        key = f"tool:{tool_use_id}" if tool_use_id else f"tool:{uuid.uuid4()}"

        error = None
        output = event.get("tool_response")
        if name == "PostToolUseFailure" or event.get("error"):
            error = {"type": "ToolError", "message": scrub_text(str(event.get("error") or "tool failed"))}
        elif isinstance(output, dict) and output.get("is_error"):
            error = {"type": "ToolError", "message": scrub_text(str(output.get("content") or output)[:500])}
        return [
            _span(
                session_id=session_id,
                key=key,
                span_type="tool",
                name=tool_name,
                input=event.get("tool_input") if isinstance(event.get("tool_input"), dict) else {"value": event.get("tool_input")},
                output=output,
                error=error,
                parent_id=state.get("current_prompt") or _span_id(session_id, "session"),
                started_at=started_at,
                duration_ms=duration_ms,
            )
        ]

    if name == "Stop":
        return [
            _span(
                session_id=session_id,
                key=f"stop:{state.get('prompts', 0)}",
                span_type="checkpoint",
                name="claude_code.turn_end",
                input={"turn": state.get("prompts", 0)},
                parent_id=state.get("current_prompt"),
                started_at=now,
            )
        ]
    return []


# ----------------------------------------------------------------------- send


def _spool_path() -> Path:
    return state_dir() / "spool.jsonl"


def _post_status(spans: List[Dict[str, Any]], *, endpoint: str, api_key: str, client: Optional[httpx.Client] = None) -> Optional[int]:
    """POST a span batch; returns the HTTP status, or None if the server was unreachable."""
    body = {"framework": FRAMEWORK, "agent_version": None, "spans": spans}
    http = client or httpx.Client(timeout=SEND_TIMEOUT_S)
    try:
        resp = http.post(
            endpoint.rstrip("/") + "/v1/spans",
            content=json.dumps(body, default=str).encode(),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        return resp.status_code
    except httpx.HTTPError:
        return None
    finally:
        if client is None:
            http.close()


def _post(spans: List[Dict[str, Any]], *, endpoint: str, api_key: str, client: Optional[httpx.Client] = None) -> bool:
    """True if delivered or permanently rejected (4xx never succeeds on retry, so don't spool it)."""
    status = _post_status(spans, endpoint=endpoint, api_key=api_key, client=client)
    if status == 401:
        print("agentreplay: API key rejected -- run `agentreplay doctor`", file=sys.stderr)
    return status is not None and status < 500


def _spool(spans: Iterable[Dict[str, Any]]) -> None:
    path = _spool_path()
    try:
        if path.exists() and path.stat().st_size > SPOOL_MAX_BYTES:
            return
        with path.open("a") as fh:
            for span in spans:
                fh.write(json.dumps(span, default=str) + "\n")
    except OSError:
        pass


def _drain_spool() -> List[Dict[str, Any]]:
    path = _spool_path()
    if not path.exists():
        return []
    spans: List[Dict[str, Any]] = []
    remaining: List[Dict[str, Any]] = []
    try:
        for line in path.read_text().splitlines():
            try:
                span = json.loads(line)
            except ValueError:
                continue
            if len(spans) < 1000:
                spans.append(span)
            else:
                remaining.append(span)
        if remaining:
            tmp_path = path.with_suffix(path.suffix + ".tmp")
            tmp_path.write_text(
                "".join(json.dumps(span, default=str) + "\n" for span in remaining)
            )
            tmp_path.replace(path)
        else:
            path.unlink()
    except OSError:
        return []
    return spans


def send_spans(spans: List[Dict[str, Any]], *, endpoint: str, api_key: str, client: Optional[httpx.Client] = None) -> bool:
    backlog = _drain_spool()
    batch = backlog + spans
    if not batch:
        return True
    ok = _post(batch, endpoint=endpoint, api_key=api_key, client=client)
    if not ok:
        _spool(batch)
    return ok


def handle_hook(stdin_text: str, *, client: Optional[httpx.Client] = None) -> int:
    """Entry point for `agentreplay claude-code hook`. Always returns 0: never block Claude Code."""
    try:
        api_key = os.environ.get("AGENTREPLAY_API_KEY")
        if not api_key or os.environ.get("AGENTREPLAY_DISABLED"):
            return 0
        event = json.loads(stdin_text or "{}")
        if not isinstance(event, dict):
            return 0
        session_id = str(event.get("session_id") or "")
        if not session_id:
            return 0
        state = _load_state(session_id)
        spans = event_to_spans(event, state)
        _save_state(session_id, state)
        if spans:
            endpoint = os.environ.get("AGENTREPLAY_ENDPOINT", DEFAULT_ENDPOINT)
            send_spans(spans, endpoint=endpoint, api_key=api_key, client=client)
    except Exception as exc:  # pragma: no cover - last-resort guard
        print(f"agentreplay claude-code hook: {type(exc).__name__}: {exc}", file=sys.stderr)
    return 0


# ---------------------------------------------------------------- install


def settings_path(scope: str, project_dir: Optional[Path] = None) -> Path:
    if scope == "user":
        return Path.home() / ".claude" / "settings.json"
    base = project_dir or Path.cwd()
    return base / ".claude" / ("settings.json" if scope == "project" else "settings.local.json")


def _is_ours(entry: Any) -> bool:
    return isinstance(entry, dict) and any(
        isinstance(h, dict) and h.get("command") == HOOK_COMMAND for h in entry.get("hooks", [])
    )


def install_hooks(path: Path) -> List[str]:
    """Merge our hooks into a Claude Code settings file; idempotent; leaves other settings alone."""
    data: Dict[str, Any] = {}
    if path.exists():
        try:
            data = json.loads(path.read_text() or "{}")
        except ValueError as exc:
            raise ValueError(f"{path} is not valid JSON ({exc}); fix or remove it, then re-run") from exc
        if not isinstance(data, dict):
            raise ValueError(f"{path} must contain a JSON object")
    hooks = data.setdefault("hooks", {})
    added = []
    for ev in HOOK_EVENTS:
        entries = hooks.setdefault(ev, [])
        if any(_is_ours(e) for e in entries):
            continue
        entry: Dict[str, Any] = {"hooks": [{"type": "command", "command": HOOK_COMMAND}]}
        if ev in ("PreToolUse", "PostToolUse", "PostToolUseFailure"):
            entry["matcher"] = "*"
        entries.append(entry)
        added.append(ev)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
    return added


def uninstall_hooks(path: Path) -> List[str]:
    if not path.exists():
        return []
    data = json.loads(path.read_text() or "{}")
    removed = []
    hooks = data.get("hooks", {})
    for ev in list(hooks):
        kept = [e for e in hooks[ev] if not _is_ours(e)]
        if len(kept) != len(hooks[ev]):
            removed.append(ev)
        if kept:
            hooks[ev] = kept
        else:
            del hooks[ev]
    if not hooks:
        data.pop("hooks", None)
    path.write_text(json.dumps(data, indent=2) + "\n")
    return removed


# ---------------------------------------------------------------- import


def _parse_ts(value: Any) -> datetime:
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return datetime.now(timezone.utc)


def transcript_to_spans(lines: Iterable[str], session_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Turn a Claude Code transcript (.jsonl) into spans. Unknown line shapes are skipped."""
    records = []
    for line in lines:
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict):
            records.append(rec)
    if not session_id:
        session_id = next((str(r["sessionId"]) for r in records if r.get("sessionId")), "") or str(uuid.uuid4())

    spans: List[Dict[str, Any]] = []
    pending: Dict[str, Dict[str, Any]] = {}
    prompt_id: Optional[str] = None
    n = 0
    session_span = _span(
        session_id=session_id,
        key="session",
        span_type="node",
        name="claude_code.session",
        input={"source": "import", "cwd": next((r.get("cwd") for r in records if r.get("cwd")), None)},
        started_at=_parse_ts(records[0].get("timestamp")) if records else None,
    )
    spans.append(session_span)

    for rec in records:
        message = rec.get("message")
        if not isinstance(message, dict):
            continue
        ts = _parse_ts(rec.get("timestamp"))
        content = message.get("content")
        if rec.get("type") == "user":
            if isinstance(content, str):
                texts = [content]
                results: List[Dict[str, Any]] = []
            else:
                blocks = content if isinstance(content, list) else []
                texts = [b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
                results = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_result"]
            for text in texts:
                if not text.strip():
                    continue
                n += 1
                sp = _span(
                    session_id=session_id,
                    key=f"prompt:{n}",
                    span_type="node",
                    name="user_prompt",
                    input={"prompt": text if _record_prompts() else "[not recorded]", "n": n},
                    parent_id=session_span["id"],
                    started_at=ts,
                )
                prompt_id = sp["id"]
                spans.append(sp)
            for res in results:
                call = pending.pop(str(res.get("tool_use_id")), None)
                if call is None:
                    continue
                call["output"] = scrub(res.get("content"))
                if res.get("is_error"):
                    call["error"] = {"type": "ToolError", "message": scrub_text(str(res.get("content"))[:500])}
                call["duration_ms"] = max(0.0, (ts - _parse_ts(call["started_at"])).total_seconds() * 1000)
        elif rec.get("type") == "assistant" and isinstance(content, list):
            usage = message.get("usage")
            texts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
            if texts or usage:
                spans.append(
                    _span(
                        session_id=session_id,
                        key=f"llm:{message.get('id') or rec.get('uuid') or len(spans)}",
                        span_type="llm",
                        name="claude_code.assistant_message",
                        input={"model": message.get("model")},
                        output={"text": "\n".join(texts), "usage": usage, "model": message.get("model")},
                        parent_id=prompt_id or session_span["id"],
                        started_at=ts,
                    )
                )
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    tool_input = block.get("input")
                    sp = _span(
                        session_id=session_id,
                        key=f"tool:{block.get('id')}",
                        span_type="tool",
                        name=str(block.get("name") or "unknown_tool"),
                        input=tool_input if isinstance(tool_input, dict) else {"value": tool_input},
                        parent_id=prompt_id or session_span["id"],
                        started_at=ts,
                    )
                    pending[str(block.get("id"))] = sp
                    spans.append(sp)
    return spans


def import_transcript(path: Path, *, endpoint: str, api_key: str, client: Optional[httpx.Client] = None) -> Dict[str, Any]:
    spans = transcript_to_spans(path.read_text().splitlines())
    run_id = spans[0]["run_id"] if spans else None
    sent = 0
    for i in range(0, len(spans), 500):
        chunk = spans[i : i + 500]
        status = _post_status(chunk, endpoint=endpoint, api_key=api_key, client=client)
        if status is None or status >= 400:
            raise RuntimeError(
                f"ingest {'was unreachable' if status is None else f'returned {status}'} "
                f"for spans {i}-{i + len(chunk)}"
            )
        sent += len(chunk)
    return {"run_id": run_id, "spans": sent}
