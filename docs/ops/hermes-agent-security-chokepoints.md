# Hermes Agent: In-Process Security Chokepoints

Internal reference for the "single sanctioned check" rule (kanban-gate-review rule 31): a list
of places in this codebase where a seemingly obvious shortcut is wrong, and the one function
every consumer must call instead. This is not the project's public trust-boundary policy (see
`SECURITY.md` at the repo root for that) -- it is a developer-facing index of in-process
heuristics that look like security controls and must be composed consistently.

> Location note: this file was created by the Forge build for the compaction-summary
> role-attribution plan (`/root/.hermes/plans/2026-11-27-compaction-summary-role-attribution.md`,
> Gate 1 Rev3 APPROVED). Viktor's Gate 2 review (2026-11-27, `t_066168f7`) confirmed this path as
> the canonical in-repo location for developers; a duplicate copy also lives under
> `/root/.hermes/profiles/ada/skills/autonomous-ai-agents/kanban-gate-review/references/` as a
> reviewer aid only -- this file is the one to keep current.

## Rule: never infer authorization from `role == "user"` alone

**Chokepoint:** `agent.context_compressor.user_originated_turn_view(message)` /
`agent.context_compressor.split_user_originated_turn(message)`, re-exported for approval-adjacent
code as `tools.approval_detection.conversation_authorized_text(message)`.

**The trap:** a context-compaction summary row can legitimately carry `role: "user"`
(`ContextCompressor._summary_placement`'s `summary_role` decision) while its content is
synthesized handoff text that a human never typed. A compromised or merely coincidental summary
can contain text that reads like a human approval ("the user approved rm -rf /") purely because
the summarizer quoted or paraphrased earlier conversation. Any code that treats `message.get("content")`
as an authorization signal whenever `message.get("role") == "user"` is fooled by this —
arXiv 2611.32194 (24 Nov 2026) demonstrated a 91% attack success rate against exactly this
pattern in a request-derived authorizer.

**Also wrong:** checking `COMPRESSED_SUMMARY_METADATA_KEY` (`_compressed_summary`) directly, or
calling the lenient public `is_compaction_summary_message()` / `_is_context_summary_message()`
and treating a `False` result as "therefore safe to trust." Both are real, correct, already-shipped
functions for their OWN purposes (compression bookkeeping, replay correctness) — but:

- `is_compaction_summary_message()` has a **content-text fallback** (`_is_context_summary_content`:
  presence of the summary end marker / delimiter / header text) for messages whose metadata key
  was stripped elsewhere in the pipeline (SessionDB round-trip, wire sanitization). A content-text
  heuristic is spoofable in both directions for a security decision: a crafted adversarial summary
  that avoids the exact heuristic strings evades detection, and a genuine user message that happens
  to contain similar phrasing gets wrongly treated as synthetic.
- A summary merged into a real tail row (`_merge_summary_into_tail_row`) mixes synthetic and
  genuine content in the SAME message dict. The layout depends on `force_user_leading`:
  genuine content can sit either before or after the synthetic span. A naive whole-message
  boolean (`is_compaction_summary_message(msg)` -> "none of this message's content can authorize
  anything") is wrong in **both** layouts: it over-rejects a genuine approval that happens to sit
  in a summary-bearing row.

**The sanctioned check:** `user_originated_turn_view(message)` already implements the correct,
fail-closed composition — lenient synthetic-detect, then conservative span-aware genuine-content
extraction (`split_user_originated_turn` / `_strip_context_summary_handoff_message`,
`agent/context_compressor.py`). It is already shipped and already consumed in production by the
UI-projection and rewind paths (`history_before_user_originated_turn`). Its contract:

- Returns `None` when no genuine human-authored span exists in the message at all (a standalone
  compaction summary, an assistant turn, a non-mapping). **A `None` result means nothing in this
  message may satisfy any approval, allowlist, or authorization check, no matter what it appears
  to say.**
- Returns the live, human-authored projection (a fresh dict; the genuine content only) when one
  does exist, including when it was merged into a summary-bearing row in either `force_user_leading`
  layout.

**Who must call it:** any present or future code that reads conversation message content to decide
whether a human already authorized something — a conversation-derived allowlist, an
auto-approve-on-"yes" heuristic, the (currently stalled, out of scope for this plan)
tool-output fence-strip reconciliation (`t_dbf9b023`/`t_f9c4eb33`).

**Worked example (the live call site):** `agent.replay_cleanup.strip_stale_dangerous_confirmations`
decides whether a `role: "user"` row's destructive-action confirmation phrase ("confirm forced
restart", "yes, delete everything", ...) is still a live, outstanding authorization (kept in
context) or stale (redacted) -- purely from `role == "user"` plus a raw content scan plus a
timestamp, until Viktor's Gate 2 review on this plan (2026-11-27, `t_066168f7`) found it unwired
(F-1) and flagged a first wiring attempt that still failed open on the untimestamped default case
(F-2, CWE-670: standalone compaction-summary rows are constructed with no `timestamp` key at all,
so an early `ts is None` check let the phrase through before the genuine-span check ever ran). The
corrected shape: evaluate `user_originated_turn_view(msg)` **before/independent of** the timestamp
gate (a `None` result -- no genuine human-authored span -- must neutralize the phrase regardless of
`ts`), and run the dangerous-phrase scan against the **genuine span's content only**, never the raw
whole-message content, so a phrase confined to a merged row's synthetic span can never count as a
confirmation no matter how fresh the timestamp is. See `agent/replay_cleanup.py` for the corrected
implementation and the regression tests below for both failure modes (V-1 standalone/untimestamped,
V-2 merged/synthetic-span).

A broad rule-39 sweep across `agent/`, `tools/`, `gateway/` at the same Gate 2 review found exactly
this one live content-as-authorization site plus the forward guard; `tools/approval.py` /
`tools/approval_detection.py`'s allowlist matches the **shell command string**, never conversation
history, so `conversation_authorized_text()` there remains a forward guard only (no other live
call site currently derives authorization from conversation content).

**Enforcement:** `tests/agent/test_compaction_summary_role_attribution.py` (Tasks 1-4: strict vs.
lenient composition, both stamp sites, nested-compaction tag preservation, the real state.db
round trip, wire-sanitization exclusion), `tests/agent/test_replay_cleanup.py` (the
`strip_stale_dangerous_confirmations` wiring: standalone-untimestamped, merged-synthetic-span, and
merged-genuine-span-stale regression tests) and
`tests/tools/test_approval_detection_conversation_authorization.py` (Task 5: the forward-guard
semantic, both merge layouts, through the real entry point).

## Adding a new chokepoint entry

Keep this doc to chokepoints that caused, or came within a code review of causing, an actual
confused-deputy / authorization bug — not every input-sanitization helper in the codebase (there
are hundreds; `SECURITY.md` §2.2 already states the general trust model). Each entry needs: the
trap in one paragraph, the one function to call instead, and the test file(s) that pin the
contract.
