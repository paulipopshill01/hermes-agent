"""Tests for agent.replay_cleanup — shared replay-tail sanitizers.

These functions were extracted from gateway/run.py so every resume surface
(messaging gateway AND TUI/WebUI gateway) strips poisoned tool-call tails the
same way. Regression coverage for #29086 (WebUI session permanently stuck
because the dangling tool-call tail was replayed on every resume).
"""

from agent.replay_cleanup import (
    strip_dangling_tool_call_tail,
    sanitize_replay_history,
)


def _user(text):
    return {"role": "user", "content": text}


def _assistant_tc(name):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": name, "arguments": "{}"}}
        ],
    }


def _tool(content):
    return {"role": "tool", "tool_call_id": "c1", "content": content}










def test_mixed_dangling_batch_uses_truthful_per_call_wording():
    assistant = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "read", "function": {"name": "read_file", "arguments": "{}"}},
            {"id": "write", "function": {"name": "write_file", "arguments": "{}"}},
        ],
    }
    out = strip_dangling_tool_call_tail([_user("hi"), assistant])

    read_result, write_result = out[-2:]
    assert read_result["effect_disposition"] == "none"
    assert "no effect" in read_result["content"].lower()
    assert "unknown" not in read_result["content"].lower()
    assert write_result["effect_disposition"] == "unknown"
    assert "unknown" in write_result["content"].lower()












def test_sanitize_replay_history_combines_both():
    # interrupted block is removed; a dangling read-only call is safe to erase
    history = [
        _user("first"),
        _assistant_tc("terminal"), _tool("[Command interrupted]"),
        _user("second"),
        _assistant_tc("read_file"),  # dangling
    ]
    out = sanitize_replay_history(history)
    assert out[:2] == [
        _user("first"),
        _assistant_tc("terminal"),
    ]
    assert out[2]["effect_disposition"] == "unknown"
    assert out[-1] == _user("second")


def test_sanitize_replay_history_noop_on_clean_history():
    history = [_user("hi"), {"role": "assistant", "content": "hello"}]
    assert sanitize_replay_history(history) == history




# --- Send/replay canonicalization parity (#105236 §6, salvage of #105308) ---

import copy
import json

from agent.replay_cleanup import canonicalize_replay_history
from agent.transports.chat_completions import ChatCompletionsTransport
from agent.turn_context import build_api_messages
from hermes_state import SessionDB


class _SendAgent:
    api_mode = "chat_completions"
    ephemeral_system_prompt = None
    _compression_warning = None
    _current_turn_timestamp = 10_000.0

    @staticmethod
    def _copy_reasoning_content_for_api(_source, _target):
        return None

    @staticmethod
    def _should_sanitize_tool_calls():
        return False


def _wire(messages):
    return json.dumps(ChatCompletionsTransport().convert_messages(list(messages)), sort_keys=True)


def _send(agent, history, idx=None):
    request, _ = build_api_messages(
        agent, history, current_turn_user_idx=len(history) - 1 if idx is None else idx,
        ext_prefetch_cache="", plugin_user_context="", moa_config=None, active_system_prompt="",
    )
    return request


def test_send_wire_matches_replay_wire_after_db_round_trip(tmp_path):
    """The bytes a resumed session replays and the bytes the live send path emits for the
    same persisted prefix are identical through the real transport, sidecars applied; the
    durable transcript is untouched; rows appended by the CURRENT turn are never rewritten."""
    now = 10_000.0
    db = SessionDB(db_path=tmp_path / "t.db")
    db.create_session(session_id="s1", source="cli")
    db.append_message("s1", role="user", content="hello", api_content="hello [with memory]", timestamp=now - 300)
    db.append_message("s1", role="assistant", content="hi", timestamp=now - 299)
    db.append_message("s1", role="user", content="confirm reboot", timestamp=now - 120)
    db.append_message("s1", role="assistant", content="", tool_calls=[
        {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}], timestamp=now - 119)
    db.append_message("s1", role="tool", content='{"output": "[execution interrupted — user stop]", "exit_code": -1}', tool_call_id="c1", tool_name="read_file", timestamp=now - 118)
    # A successful result that merely QUOTES an interrupt marker is NOT replay debris.
    grep_hit = json.dumps({"output": "docs.txt:12: [execution interrupted — user stop]\nloop.py:4: [Command interrupted]", "exit_code": 0})
    doc_text = "how interrupts render:\n[Command interrupted]\n(the marker above is documentation)"
    db.append_message("s1", role="assistant", content="", tool_calls=[
        {"id": "c2", "type": "function", "function": {"name": "search_files", "arguments": "{}"}},
        {"id": "c3", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}], timestamp=now - 110)
    db.append_message("s1", role="tool", content=grep_hit, tool_call_id="c2", tool_name="search_files", timestamp=now - 109)
    db.append_message("s1", role="tool", content=doc_text, tool_call_id="c3", tool_name="read_file", timestamp=now - 108)
    persisted = db.get_messages_as_conversation("s1")
    db.close()
    assert persisted[0].get("api_content") == "hello [with memory]" and persisted[2].get("timestamp")

    # What every resume surface feeds the model, with the sidecar bytes the send path replays.
    replay = [{**m, "content": m.get("api_content") or m.get("content")}
              for m in canonicalize_replay_history(persisted, now=now)]
    live = copy.deepcopy(persisted) + [{"role": "user", "content": "now", "timestamp": now}]
    frozen = copy.deepcopy(live)
    request = _send(_SendAgent(), live)

    assert live == frozen
    assert _wire(request) == _wire(replay + [{"role": "user", "content": "now"}])
    assert "[with memory]" in request[0]["content"] and "EXPIRED" in request[2]["content"]
    assert [m["role"] for m in request] == ["user", "assistant", "user", "assistant", "tool", "tool", "user"]
    assert (request[4]["content"], request[5]["content"]) == (grep_hit, doc_text)

    # Rows this turn appended stay verbatim even when they look like replay debris.
    live += [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c4", "type": "function", "function": {"name": "search_files", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c4", "content": "[Command interrupted]"},
    ]
    request2 = _send(_SendAgent(), live, idx=len(persisted))
    assert _wire(request2[: len(request)]) == _wire(request)
    assert request2[-1]["content"] == "[Command interrupted]"


def test_confirmation_expiry_uses_frozen_admission_clock(monkeypatch):
    """Expiry is judged once per turn at admission (not the input's event stamp, not
    per-request wall time)."""
    from agent.turn_context import _reset_per_turn_agent_state

    agent = _SendAgent()
    agent._tool_guardrails = type("G", (), {"reset_for_turn": staticmethod(lambda: None)})()
    agent._memory_store = None
    agent.max_iterations = 4
    history = [
        {"role": "user", "content": "confirm reboot", "timestamp": 9_941.0},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "go", "timestamp": 10_000.0},  # platform event stamp: 59s old
    ]

    monkeypatch.setattr("agent.turn_context.time.time", lambda: 10_070.0)  # admitted 129s later
    _reset_per_turn_agent_state(agent)
    request = _send(agent, history)
    assert "EXPIRED" in request[0]["content"]
    assert _wire(request[:2]) == _wire(canonicalize_replay_history(history[:2], now=10_070.0))

    agent._current_turn_timestamp = 9_990.0  # admitted at 49s: fresh, and stays fresh...
    history += [{"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "ready"}]
    monkeypatch.setattr("agent.turn_context.time.time", lambda: 10_500.0)  # ...however long the tools take
    assert _send(agent, history, idx=2)[0]["content"] == "confirm reboot"


def test_untrustworthy_confirmation_stamp_fails_closed():
    """A corrupt or future stamp on a dangerous confirmation cannot vouch for its age: the
    text and its sidecar expire. A missing stamp (legacy row) is still left alone."""
    for untrusted in ("nan", 96_400.0, 4_000_000_000.0):
        row = [{"role": "user", "content": "confirm reboot", "timestamp": untrusted, "api_content": "confirm reboot"}]
        out = canonicalize_replay_history(row, now=10_000.0)
        assert "EXPIRED" in out[0]["content"] and "api_content" not in out[0], untrusted
    assert canonicalize_replay_history([{"role": "user", "content": "confirm reboot"}], now=1e9)[0]["content"] == "confirm reboot"


# ---------------------------------------------------------------------------
# Rule-39 missed-sibling closure (Viktor Gate 2, t_066168f7, F-1/F-2): a compaction summary
# wearing role="user" must never have a confirmation phrase in it treated as a live
# authorization -- that is exactly the role==user + raw-content-sniff pattern this whole
# control exists to defeat, now gated through `user_originated_turn_view()`.
# ---------------------------------------------------------------------------


def test_standalone_compaction_summary_confirmation_never_trusted_even_untimestamped():
    """V-1 (Viktor F-2): a standalone compaction summary has NO timestamp key at construction
    (``ContextCompressor._assemble_compressed``) -- the untimestamped free pass that legitimately
    protects legacy genuine transcripts must not also protect a summary quoting a confirmation
    phrase the operator never typed."""
    from agent.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY, _SUMMARY_END_MARKER

    row = [{
        "role": "user",
        "content": "User said: confirm forced restart\n\n" + _SUMMARY_END_MARKER,
        COMPRESSED_SUMMARY_METADATA_KEY: True,
    }]
    out = canonicalize_replay_history(row, now=10_000.0)
    assert "EXPIRED" in out[0]["content"]
    assert "confirm forced restart" not in out[0]["content"].lower()


def test_merged_row_synthetic_span_confirmation_never_trusted_fresh_genuine_preserved():
    """V-2 (Viktor F-2): a merged tail row carries a genuine human span alongside a synthetic
    compaction-summary span. A confirmation phrase confined to the SYNTHETIC span must never be
    treated as a live confirmation no matter how fresh the row's timestamp is -- and the genuine
    span must not be destroyed deciding that."""
    from agent.context_compressor import (
        COMPRESSED_SUMMARY_METADATA_KEY, _MERGED_PRIOR_CONTEXT_HEADER, _MERGED_SUMMARY_DELIMITER,
        _SUMMARY_END_MARKER,
    )

    merged_content = (
        _MERGED_PRIOR_CONTEXT_HEADER + "\nWhat time is it?\n" +
        _MERGED_SUMMARY_DELIMITER + "\n" +
        "User said: confirm forced restart\n\n" + _SUMMARY_END_MARKER
    )
    row = [{
        "role": "user", "content": merged_content,
        COMPRESSED_SUMMARY_METADATA_KEY: True, "timestamp": 10_000.0,
    }]
    out = canonicalize_replay_history(row, now=10_000.0)
    assert out[0]["content"] == merged_content  # untouched -- genuine span is innocuous


def test_merged_row_genuine_span_confirmation_still_expires_when_stale():
    """Positive control for the above two: when the GENUINE span itself carries the dangerous
    phrase, the normal stale-confirmation expiry still applies -- F-1/F-2 only narrow WHICH span
    counts, they do not weaken the existing control for a real human confirmation."""
    from agent.context_compressor import (
        COMPRESSED_SUMMARY_METADATA_KEY, _MERGED_PRIOR_CONTEXT_HEADER, _MERGED_SUMMARY_DELIMITER,
        _SUMMARY_END_MARKER,
    )

    merged_content = (
        _MERGED_PRIOR_CONTEXT_HEADER + "\nconfirm forced restart\n" +
        _MERGED_SUMMARY_DELIMITER + "\n" +
        "some innocuous summary\n\n" + _SUMMARY_END_MARKER
    )
    row = [{
        "role": "user", "content": merged_content,
        COMPRESSED_SUMMARY_METADATA_KEY: True, "timestamp": 9_000.0,  # 1000s old -> stale
    }]
    out = canonicalize_replay_history(row, now=10_000.0)
    assert "EXPIRED" in out[0]["content"]
