from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

from agent.memory.compactor import compact, _count_tokens_approx
from agent.tools import get_schemas
from agent.security import runner as _runner
from openai import APIConnectionError, APIError, APITimeoutError, BadRequestError, InternalServerError, RateLimitError

from .prompts import _build_call_kwargs, apply_prompt_hints, _log_llm_request
from .tool_calls import _tool_result_message, _FakeToolCall, execute_tool, _parse_raw_tool_calls
from .streaming import _stream_response, _strip_tool_blocks, _is_narrating_tool_use, _has_unexecuted_agent_exec, _has_pseudo_tool_tag, _mark_unexecuted_agent_exec, _has_fake_tool_summary, _has_harness_marker, _unexecuted_tool_names, _gpu_slot, build_streamed_choice, StreamStalledError, REASONING_CUT
from .cache_tracker import check_cache, mark_request
from .history_ops import (
    _merge_consecutive_assistants, _collapse_tool_rounds, _truncate_large_messages,
    apply_code_from_history_gated,
)
from . import diagnostics
from . import markers
from . import prompt_cache
from . import turn_batch
from . import turn_errors
from . import turn_guards
from .turn_errors import NoUsableModelError  # re-exported: run_turn raises it
from .turn_guards import MUTATING_TOOLS
from . import vision as _vision
from .turn_setup import normalize_api_messages, select_tools
from . import attempt_ledger
from .loop_detector import LoopDetector
from .confidence import ConfidenceMonitor
from .context_budget import compaction_message_cap, compaction_trigger_budget, effective_ctx_window
from . import context_state

if TYPE_CHECKING:
    from openai import AsyncOpenAI
    from agent.config import Config

logger = logging.getLogger(__name__)

# Placeholder kept in history in place of a reply the answer check rejected.
_MAX_REASONING_CUTS = 3
_REASONING_CUT_NOTE = (
    "Your previous reasoning was stopped because it started repeating itself, and "
    "nothing from it was kept. Do not restart the whole analysis: take the next "
    "concrete step now with a tool call, keeping the reasoning short.")
_REASONING_CUT_PLACEHOLDER = "[removed: reasoning stopped by the repetition guard]"
# Consecutive replies cut off at the output-token limit that are continued.
_MAX_LENGTH_CONTINUES = 3
_LENGTH_CONTINUE_NOTE = (
    "Your last reply was cut off at the output-token limit. Continue it from exactly "
    "where it stopped. Do not repeat anything already written and do not comment on the cut.")
# Loop guard: the first trip in a turn warns instead of ending the turn.
_LOOP_WARN_PLACEHOLDER = "[not run: tool calls held back by the loop guard]"
_LOOP_WARN_NOTE = (
    "Those tool calls were not run: they repeat calls you already made ({summary}) "
    "and the results will not change. Do not send them again. Use what you already "
    "learned, change the file or the approach, and continue. If they come again, the "
    "session will be stopped.")
_ANSWER_DISCARDED = "[removed: reply rejected by answer check ({label}) — not shown to the user]"


async def _post_turn_capture_and_summarize(
    qa_logger,
    config: "Config",
    turn_id: int,
    user_input: str,
    response: str,
    tool_calls: list[str],
    modified_files: list[str],
    on_summarized=None,
    model_calls: list[dict] | None = None,
    duration: float = 0.0,
    changeset: dict | None = None,
) -> None:
    try:
        q_path, a_path = await asyncio.gather(
            qa_logger.capture_q(turn_id, user_input),
            qa_logger.capture_a(turn_id, response, tool_calls=tool_calls, modified_files=modified_files,
                                model_calls=model_calls, duration=duration, changeset=changeset),
        )
        if config.ui.q_summaries:
            from agent.summarizer import summarize_turn_background
            wrote = await summarize_turn_background(config, q_path, a_path)
            if wrote and on_summarized is not None:
                try:
                    on_summarized()
                except Exception:
                    logger.debug("_post_turn_capture_and_summarize: on_summarized callback error (ignored)")
    except Exception:
        logger.exception("_post_turn_capture_and_summarize: error (ignored)")


# Usage fraction at which the model is told where it stands. Below this the
# notice is pure overhead; above it the model still has room to change tactics.
_BUDGET_NOTICE_FRAC = 0.60
_BUDGET_NOTICE_KIND = "context_budget"

_TOOL_SCHEMA_TOKENS: dict[tuple[str, ...], int] = {}


def _tool_schema_tokens(tools) -> int:
    """Token cost of the `tools` payload, which never appears in `messages`.

    The pre-flight estimate counted the conversation and nothing else, but every
    request also ships the full JSON schema of each offered tool. That is 82
    tools and ~13k tokens here -- a fifth of a 64k slot, charged on every call
    and invisible to the budget. The effect is not a rare overflow: compaction
    fires ~13k tokens late on EVERY turn, so the agent runs that much closer to
    the ceiling than its own budget notice claims. It showed up as a hard
    rejection only once (a 67903-token request against a 65536-token slot, with
    no "Pre-flight ... compacting" line before it, because the estimate had
    stayed under the 49152 trigger the whole time).

    Same reasoning as the image charge below: what goes on the wire has to be
    counted, not just what is in the message list.

    Cached on the tuple of tool names, since progressive disclosure changes the
    offered set between iterations but the schemas themselves do not.
    """
    if not tools:
        return 0
    key = tuple(t.get("function", {}).get("name", "") for t in tools)
    hit = _TOOL_SCHEMA_TOKENS.get(key)
    if hit is None:
        hit = _count_tokens_approx([{"content": json.dumps(tools)}])
        _TOOL_SCHEMA_TOKENS[key] = hit
    return hit




def _apply_budget_notice(messages: list[dict], config, injected) -> list[dict]:
    """Keep at most one live context-budget notice at the tail of history.

    The prompt prefix stays byte-identical (prompt caching depends on it), so
    the notice rides at the end and the previous one is dropped rather than
    accumulating a stale trail of percentages.
    """
    snap = context_state.current()
    kept = [m for m in messages if m.get("_injected_kind") != _BUDGET_NOTICE_KIND]
    if snap is None or snap.window <= 0 or snap.fraction < _BUDGET_NOTICE_FRAC:
        return kept
    # Never split an assistant tool_calls message from its tool results — a
    # user message wedged in between is an invalid exchange for most APIs.
    if kept and kept[-1].get("role") == "assistant" and kept[-1].get("tool_calls"):
        return kept
    return kept + [injected(_BUDGET_NOTICE_KIND, context_state.format_budget_line(snap))]


def _run_verify_command(command: str, cwd: str, timeout_s: int) -> tuple[int, str]:
    """Run the configured project verify command; returns (returncode, combined output).

    Runs in the shell-tool sandbox, never on the host: the command executes
    agent-writable code (tests, conftest.py). No sandbox → fails closed with a
    non-zero result. A timeout is a synthetic non-zero result, not an exception.
    """
    from agent.security import runner
    try:
        res = runner.run_shell(command, cwd=cwd, timeout=timeout_s,
                               cpu_seconds=timeout_s, network=runner.policy_network())
    except Exception as e:
        return 1, f"[verify] could not run in the sandbox: {e}"
    out = (res.stdout or "") + (res.stderr or "")
    if res.timed_out:
        return 1, f"[verify] command timed out after {timeout_s}s\n{out}"
    return res.returncode, out


def _is_tool_call_parse_error(exc: BaseException) -> bool:
    """True for a 5xx whose body says the model's tool call would not parse.

    Content failure, not transport failure: the endpoint answered, the response
    was simply unusable. Matched on the message because that is all the server
    gives us — llama.cpp sends type "server_error" for this alongside genuine
    internal errors, so the type alone cannot separate them.
    """
    msg = str(turn_errors.error_body(exc).get("message") or "") or str(exc)
    low = msg.lower()
    return "parse tool call" in low or "tool call arguments as json" in low


def _is_tool_call_rejected_by_gateway(exc: BaseException) -> bool:
    """True when a gateway hides an unparsable tool call behind a generic error.

    Tiiny's gateway drops the engine's "unparsed peg-native output" and sends
    `502 proxy_error "Upstream chat stream failed"` inside the 200 stream. The
    same text also reports a crashed instance, so it only counts once the stream
    had begun a tool call (flag set in streaming._stream_response).
    """
    return (getattr(exc, "tool_call_started", False)
            and "upstream chat stream failed" in str(exc).lower())


def _is_model_not_found(exc: BaseException) -> bool:
    """True for a 400 whose body says the endpoint does not serve the model id
    we asked for (e.g. llama.cpp/router restarted with a different alias).

    The endpoint is up but the configured (base_url, model) pair cannot exist —
    an availability failure like an unreachable host, not a content failure.
    Matched on the message because that is all the server gives us; the body is
    the OpenAI error envelope with type "invalid_request_error".
    """
    msg = str(turn_errors.error_body(exc).get("message") or "") or str(exc)
    low = msg.lower()
    if "model" not in low:
        return False
    # llama.cpp/vLLM: "model X not found"; OpenRouter: "X is not a valid model
    # ID"; OpenAI: code "model_not_found" / "does not exist".
    return any(p in low for p in _MODEL_NOT_FOUND_PHRASES)


_MODEL_NOT_FOUND_PHRASES = (
    "not found", "no such model", "not a valid model", "invalid model",
    "unknown model", "model_not_found", "does not exist",
)


def _active_entry_ctx(config: "Config") -> int:
    """Configured ctx_window of the active (base_url, model) entry, or 0.

    Lets the ctx-exceeded handler tell a model served at its real window from
    one answering with a tiny default — the latter means the endpoint is not
    serving the model we expect (a box waking from suspend, a router that loaded
    the wrong preset), i.e. the model is effectively unavailable.
    """
    try:
        active = (config.llm.base_url, config.llm.model)
        for e in (config.model_entries or {}).values():
            if (e.base_url, e.model or config.llm.model) == active:
                return int(getattr(e, "ctx_window", 0) or 0)
    except Exception:
        pass
    return 0


def _schema_weak(config: "Config") -> bool:
    """True when this endpoint has a recorded history of malformed tool calls.

    Best-effort: a metrics read must never be able to fail a turn, and an
    unknown model (no history) is treated as not weak.
    """
    try:
        from agent.metrics.model_reliability import is_schema_weak
        from agent.metrics.model_stats import resolve_entry_name
        return is_schema_weak(resolve_entry_name(config))
    except Exception:
        return False


# What a part of the loop returns to send it round again. None: go on with the
# next part; a (reply, messages) tuple: the turn is over.
_AGAIN = object()
_MAX_NUDGES = 3
_TEXT_CALL_KIND = "text_call_nudge"
_NO_TOOL_SENTINEL = "NO_TOOL_NEEDED:"
_READ_PATH_WARN_THRESHOLD = 3   # inject warning into result
_READ_PATH_STOP_THRESHOLD = 8   # hard ceiling — turn ends only after auto-advance fails to unstick
_EDIT_FILE_FAIL_THRESHOLD = 2


@dataclass
class TurnCallbacks:
    """What a front end can listen to while a turn runs; every one optional."""
    on_token: Callable | None = None
    on_tool_call: Callable | None = None
    on_tool_result: Callable | None = None
    on_tool_record: Callable | None = None
    on_usage: Callable | None = None
    on_progress: Callable | None = None
    on_loop_detected: Callable | None = None
    on_phase: Callable | None = None
    on_injected_message: Callable | None = None
    on_reasoning: Callable | None = None
    on_context_size: Callable | None = None
    on_truncation: Callable | None = None


@dataclass
class TurnState:
    """Everything the loop remembers from one round to the next."""
    iter_count: int = 0
    total_iter_count: int = 0           # not reset by a goal check
    content_parts: list[str] = field(default_factory=list)
    nudge_count: int = 0
    no_tool_empty: int = 0              # no_tool_needed calls that carried no prose answer
    justify_pending_content: str | None = None
    justify_messages_snapshot: list | None = None  # messages just after the original response, before the justify prompt
    length_continues: int = 0           # in a row; a tool round resets it
    read_path_counts: dict = field(default_factory=dict)
    read_advance: dict[str, int] = field(default_factory=dict)      # per-path auto-advance offset
    edit_file_fails: dict[str, int] = field(default_factory=dict)
    delivered_results: list[str] = field(default_factory=list)      # this batch, as the model reads it
    raw_results: list[str] = field(default_factory=list)            # this batch, uncompacted
    dirty: bool = False                 # a mutating tool call succeeded this turn
    verify_attempts: int = 0            # verify runs so far this turn
    # Failure handling, each bounded per turn.
    stall_retry_count: int = 0
    tier_escalated: bool = False        # auto-tier: at most one mid-turn fast->strong switch
    failover_count: int = 0             # remote->local failovers taken
    rate_limit_count: int = 0           # 429 backoff-retries taken
    toolparse_retry_count: int = 0      # unparseable-tool-call retries taken
    transport_retry_count: int = 0      # same-request retries after a dropped socket/timeout
    self_retry_count: int = 0           # retries on the only live endpoint when no failover target exists
    ctx_shrink_count: int = 0           # compact-and-retry rounds after an exceed_context_size_error
    # Guards.
    error_streak: int = 0               # consecutive iterations where every tool call errored
    prev_round_results: dict[str, str] = field(default_factory=dict)  # signature -> result, previous tool round
    repeat_temperature: float | None = None  # sampling bump for the next request
    reasoning_cut_count: int = 0        # re-runs after the repetition guard cut the reasoning
    loop_warned: bool = False           # loop guard already warned once this turn
    health_probes_done: set[str] = field(default_factory=set)
    answer_retried: bool = False
    # token_watch
    watch_retries: int = 0              # retry actions taken this turn
    watch_notes: dict[str, int] = field(default_factory=dict)  # note actions taken, per scenario
    watch_tool_note: str | None = None  # lands after this round's tool results
    watch_claim: dict | None = None     # claim event of the latest model call
    watch_temperature: float | None = None  # retry temperature, either direction
    watch_outcome: dict | None = None   # action awaiting its effect on the next call


class _Reply:
    """One answer of the model, and the side-log rows that belong to it."""

    def __init__(self) -> None:
        self.choice = None
        self.msg = None
        self.finish_reason: str | None = None
        self.reasoning: str = ""
        self.token_stats: list[dict] = []
        self.reasoning_ref: int | None = None
        self.tokstats_ref: int | None = None

    def stamp(self, m: dict) -> dict:
        ref = self.reasoning_ref
        extra: dict = {}
        if self.reasoning:
            extra["_reasoning_content"] = self.reasoning
        # Not consumed (unlike the reasoning ref): the narration-fallback
        # check stamps a throwaway copy first, which would otherwise take
        # the ref from the message that actually lands in history. The UI
        # dedupes a ref seen on two messages.
        if self.tokstats_ref is not None:
            extra["_tokstats_ref"] = self.tokstats_ref
        if ref is None:
            return {**m, **extra} if extra else m
        self.reasoning_ref = None
        return {**m, "_reasoning_ref": ref, **extra}


async def run_turn(
    messages: list[dict],
    config: "Config",
    client: "AsyncOpenAI",
    on_token=None,
    on_tool_call=None,
    on_tool_result=None,
    on_tool_record=None,
    on_usage=None,
    on_progress=None,
    on_loop_detected=None,
    on_phase=None,
    on_injected_message=None,
    on_reasoning=None,
    on_context_size=None,
    on_truncation=None,
    facts_store=None,
    turn_index: int | None = None,
    side_log=None,
    inject_queue: asyncio.Queue | None = None,
    excluded_tools: set[str] | None = None,
    project_memory_store=None,
    session_id: str | None = None,
    stop_event: asyncio.Event | None = None,
    partial_sink: list | None = None,
    _depth: int = 0,
) -> tuple[str, list[dict]]:
    """Run one user turn to its end: (reply, messages).

    The signature is shared with ipc.run_turn_ipc, its drop-in for parallel mode.
    """
    turn = _Turn(messages, config, client, TurnCallbacks(
        on_token=on_token,
        on_tool_call=on_tool_call,
        on_tool_result=on_tool_result,
        on_tool_record=on_tool_record,
        on_usage=on_usage,
        on_progress=on_progress,
        on_loop_detected=on_loop_detected,
        on_phase=on_phase,
        on_injected_message=on_injected_message,
        on_reasoning=on_reasoning,
        on_context_size=on_context_size,
        on_truncation=on_truncation,
    ))
    turn.facts_store = facts_store
    turn.turn_index = turn_index
    turn.side_log = side_log
    turn.inject_queue = inject_queue
    turn.project_memory_store = project_memory_store
    turn.session_id = session_id
    turn.stop_event = stop_event
    turn.partial_sink = partial_sink
    turn.prepare(excluded_tools)
    return await turn.run()


class _Turn:
    """The turn loop. `run` repeats `_round`; the methods after it are its parts,
    in the order they run, then the failure handlers and the helpers."""

    def __init__(self, messages: list[dict], config: "Config", client: "AsyncOpenAI",
                 callbacks: TurnCallbacks) -> None:
        self.messages = messages
        self.config = config
        self.client = client
        self.cb = callbacks
        self.st = TurnState()
        self.facts_store = None
        self.turn_index: int | None = None
        self.side_log = None
        self.inject_queue: asyncio.Queue | None = None
        self.project_memory_store = None
        self.session_id: str | None = None
        self.stop_event: asyncio.Event | None = None
        self.partial_sink: list | None = None
        self.budget = 0     # usage at which compaction fires, as of this round

    def prepare(self, excluded_tools: set[str] | None) -> None:
        config = self.config
        # Reset web search rate limit counters each turn.
        if config.web_search.enabled:
            from agent.tools.web_search.main import reset_turn_state
            reset_turn_state()
        self._ts_cfg = getattr(config, "turn_signals", None)
        self.tools, self._refresh_tools, self.compaction_on = select_tools(
            get_schemas(), config, excluded_tools)
        _max_iter_raw = config.llm.max_iterations
        self.max_iter = None if (_max_iter_raw is None or _max_iter_raw == 0) else max(1, int(_max_iter_raw))
        self.goal = config.llm.goal
        self.goal_max_iter = max(1, int(config.llm.goal_max_iterations))
        self.loop_cfg = config.loop_guard
        self.loop_detector = None
        if self.loop_cfg.enabled:
            self.loop_detector = LoopDetector(
                window=int(self.loop_cfg.window),
                threshold=int(self.loop_cfg.repeat_threshold),
                per_tool_threshold=self.loop_cfg.per_tool_threshold,
                per_tool_call_cap=getattr(self.loop_cfg, "per_tool_call_cap", None),
                near_window=int(getattr(self.loop_cfg, "near_window", 0) or 0),
                near_threshold=int(getattr(self.loop_cfg, "near_repeat_threshold", 0) or 0),
            )
        self.verify_cfg = config.verify
        self.conf_cfg = config.confidence_guard
        self.confidence_monitor = None
        if self.conf_cfg.enabled:
            self.confidence_monitor = ConfidenceMonitor(
                window=int(self.conf_cfg.window),
                error_rate_threshold=float(self.conf_cfg.error_rate_threshold),
                null_rate_threshold=float(self.conf_cfg.null_rate_threshold),
                dup_rate_threshold=float(self.conf_cfg.dup_rate_threshold),
                score_threshold=float(self.conf_cfg.score_threshold),
                inject_cooldown=int(self.conf_cfg.inject_cooldown),
                schema_sensitive=_schema_weak(config),
            )
        if self.cb.on_progress is not None:
            try:
                self.cb.on_progress(0, self.max_iter if self.max_iter is not None else -1)
            except Exception:
                pass
        # Tee every LLM usage report into a per-call side-log so daily-use sessions
        # carry a persistent timing trail (ttft / gen / tok-s) — not just the live
        # in-memory spinner stats.
        self._usage_sink = self.cb.on_usage if self.side_log is None else self._on_usage_logged
        self._watch_cfg = getattr(config, "token_watch", None)

    async def run(self) -> tuple[str, list[dict]]:
        while True:
            outcome = await self._round()
            if outcome is not _AGAIN:
                return outcome

    async def _round(self):
        """One request to the model and everything its answer leads to."""
        self._checkpoint_partial()
        # Re-expose any tools the model activated via find_tools last iteration.
        if self._refresh_tools is not None:
            self.tools = self._refresh_tools()
        self._take_user_input()
        await self._fit_context()
        api_messages, step = self._outbound()
        if step is not None:
            return step
        reply = _Reply()
        step = await self._ask_model(api_messages, reply)
        if step is None:
            step = self._note_reply(reply)
        if step is not None:
            return step
        tool_calls = self._tool_calls_of(reply)
        if tool_calls:
            return await self._tool_round(tool_calls, reply)
        return await self._final_answer(reply)

    def _take_user_input(self) -> None:
        """Messages the user sent while the turn was running."""
        if self.inject_queue is not None:
            drained: list[dict] = []
            while True:
                try:
                    injected = self.inject_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                drained.append({"role": "user", "content": f"[mid-turn message from user]: {injected}"})
                self._phase("user_injected", injected[:60])
            if drained:
                if self.st.justify_pending_content is not None:
                    # The justify exchange is thrown away once answered, and this
                    # text would go with it. The user has moved on: keep the
                    # answer, drop the question about it.
                    self.messages = self.st.justify_messages_snapshot
                    self.st.content_parts += [self.st.justify_pending_content, "\n\n"]
                    self.st.justify_pending_content = None
                    self.st.justify_messages_snapshot = None
                    self.st.nudge_count = 0
                # Single concat instead of rebuilding the list per drained item.
                self.messages = self.messages + drained
                # Taken off the queue: a turn that dies on this call must not
                # take the text with it.
                self._checkpoint_partial()

    async def _fit_context(self) -> None:
        """Price the request, publish the budget, compact when over it."""
        token_est = _count_tokens_approx(self.messages)
        # Images are markers in `messages` (a few tokens) but real pixels on the
        # wire, so the text count understates the prompt by thousands of tokens.
        # Charge them here or a couple of screenshots silently overflow the ctx.
        token_est += _vision.estimated_image_tokens(self.messages, self.config)
        # Likewise the tool schemas: never in `messages`, always on the wire.
        token_est += _tool_schema_tokens(self.tools)
        self._notify_ctx(token_est)
        self.budget = compaction_trigger_budget(
            self.config, self.confidence_monitor.signal() if self.confidence_monitor else None)
        # Publish the budget so read_file can price a whole-file read against
        # the remaining headroom instead of discovering it after compaction.
        context_state.publish(token_est, self.budget, effective_ctx_window(self.config))
        self.messages = _apply_budget_notice(self.messages, self.config, self._injected)
        _defer, _defer_why = (
            prompt_cache.defer_for_cache(self.config, self.messages, token_est, self.budget)
            if token_est > self.budget else (False, ""))
        if _defer:
            # Opt-in: hold the compaction while the provider's prompt cache is
            # still warm, so the rewrite does not throw a live cache away.
            logger.info("Pre-flight: %d tokens over budget %d, deferring compaction (%s)",
                        token_est, self.budget, _defer_why)
            self._phase("compact_deferred", _defer_why)
        elif token_est > self.budget:
            logger.warning("Pre-flight: estimated %d tokens exceeds budget %d, compacting...", token_est, self.budget)
            self._phase("compact", f"{token_est}→budget {self.budget}")
            self.messages = await compact(self.messages, self.config, self.client, facts_store=self.facts_store, turn_index=self.turn_index, project_memory_store=self.project_memory_store, session_id=self.session_id)
            context_state.note_compaction()
            token_est = _count_tokens_approx(self.messages)
            self._phase("compact_done", f"{token_est} tokens")
            if token_est > self.budget:
                self._phase("truncate", f"to fit {self.budget}")
                self.messages = _truncate_large_messages(self.messages, self.budget)
                logger.warning("Post-truncation: %d tokens (budget %d)", _count_tokens_approx(self.messages), self.budget)

    def _outbound(self):
        """(messages as sent, step): the history normalised and screened."""
        api_messages = normalize_api_messages(self.messages, self.config)

        # Privacy routing: if the active endpoint is remote and the outbound
        # payload carries a secret, redact / reroute-local / block per policy.
        # Local endpoints are exempt (nothing leaves the machine).
        if getattr(getattr(self.config, "privacy", None), "enabled", False):
            from agent.core import model_routing
            decision = model_routing.route_privacy(self.config, api_messages)
            action = decision["action"]
            if action == "redact":
                api_messages = decision["messages"]
                self._phase("privacy_redact", f"{decision['n']} msg(s) masked → remote")
                logger.info("privacy: redacted %d message(s) before remote send", decision["n"])
            elif action == "switch":
                new_client = model_routing.switch_to_entry(self.config, decision["entry"])
                if new_client is not None:
                    self.client = new_client
                    self._phase("privacy_local", f"-> {self.config.llm.model}")
                    logger.warning("privacy: secret in payload — routed turn to local '%s'", decision["entry"])
                    return None, _AGAIN  # re-run loop top; endpoint now local, policy passes
            elif action == "block":
                reason = decision["reason"]
                self._phase("privacy_block", reason)
                logger.warning("%s", reason)
                return None, (reason, self.messages)
        return api_messages, None

    async def _ask_model(self, api_messages: list[dict], reply: _Reply):
        """One request. Fills *reply*; a failure is retried, failed over or raised."""
        try:
            if self.cb.on_token is not None:
                await self._request_streamed(api_messages, reply)
            else:
                await self._request_whole(api_messages, reply)
            turn_errors.record_model_outcome(self.config, "success")
            attempt_ledger.note_round(str(self.config.llm.model), len(reply.reasoning or ""))
            self.st.repeat_temperature = None   # the bump buys one answered request
            # The repetition guard cut the reasoning before any answer or tool
            # call. Ending the turn on that empty reply stopped whole sessions
            # (models-test novel-lang-xl 2026-12-06: 9 of 16). Re-run the call
            # with a note instead, a bounded number of times.
            if (getattr(reply.choice, "finish_reason", None) == REASONING_CUT
                    and not (getattr(reply.msg, "content", None) or "").strip()
                    and not getattr(reply.msg, "tool_calls", None)
                    and self.st.reasoning_cut_count < _MAX_REASONING_CUTS):
                self.st.reasoning_cut_count += 1
                _bump = float(getattr(self.loop_cfg, "repeat_temperature", 0.0) or 0.0)
                self.st.repeat_temperature = _bump if _bump > 0 else None
                logger.warning("run_turn: reasoning cut by repetition guard — re-running %d/%d",
                               self.st.reasoning_cut_count, _MAX_REASONING_CUTS)
                self._phase("reasoning_cut", f"re-running {self.st.reasoning_cut_count}/{_MAX_REASONING_CUTS}")
                # An assistant placeholder keeps user/assistant alternation for
                # templates that require it (the call may follow a user message).
                self.messages = self.messages + [
                    {"role": "assistant", "_source": "harness",
                     "content": markers.mark(_REASONING_CUT_PLACEHOLDER)},
                    self._injected("reasoning cut", _REASONING_CUT_NOTE, _nudged=True),
                ]
                return _AGAIN
            self.st.watch_temperature = None
        except StreamStalledError as e:
            return self._on_stall(e)
        except BadRequestError as e:
            return await self._on_bad_request(e)
        except RateLimitError as e:
            return await self._on_rate_limit(e)
        except (APIConnectionError, APITimeoutError, InternalServerError, APIError) as e:
            return await self._on_endpoint_error(e)
        return None

    def _announce_cache(self) -> None:
        if self.config.llm.cache_ttl > 0:
            _warm, _rem, _cache_msg = check_cache(self.config.llm.base_url, self.config.llm.model, self.config.llm.cache_ttl)
            if _cache_msg:
                logger.info("%s", _cache_msg)
                self._phase("cache", _cache_msg)

    async def _request_streamed(self, api_messages: list[dict], reply: _Reply) -> None:
        self._announce_cache()
        self._phase("generating", f"iter {self.st.iter_count + 1}/{'∞' if self.max_iter is None else self.max_iter}")
        def _on_stall_progress(waiting_for: str, secs: int, budget: int = 0) -> None:
            # Backend quiet but not yet declared wedged: surface a heartbeat so a
            # slow prefill never looks frozen, and remind the user they can interrupt.
            # "Ns of Ms" carries the model's own budget (adaptive for prefill), so
            # the UI can tell "slow but normal" from "past what this model needs".
            of = f" of {budget}s" if budget > 0 else ""
            self._phase("waiting",
                   f"{secs}s{of} — backend quiet ({waiting_for}); interrupt to abort")
        with turn_guards.temperature_override(self.config, self.st.repeat_temperature), \
                turn_guards.temperature_override(self.config, self.st.watch_temperature, allow_lower=True):
            finish_reason, full_content, raw_tool_calls, reply.reasoning = await _stream_response(
                self.client, self.config, api_messages, self.tools, self.cb.on_token,
                on_usage=self._usage_sink, on_reasoning=self.cb.on_reasoning, stop_event=self.stop_event,
                on_stall_progress=_on_stall_progress,
                token_stats_out=reply.token_stats,
                watch_cut_ok=self.st.watch_retries < int(getattr(self._watch_cfg, "max_retries", 0)),
                watch_ctx=self._watch_ctx(),
                **({"continuing": True} if self.st.length_continues else {}),
            )
        if self.config.llm.cache_ttl > 0:
            mark_request(self.config.llm.base_url, self.config.llm.model)

        reply.choice = build_streamed_choice(finish_reason, full_content, raw_tool_calls, reply.reasoning)
        reply.msg = reply.choice.message

    async def _request_whole(self, api_messages: list[dict], reply: _Reply) -> None:
        self._announce_cache()
        api_messages_sent = apply_prompt_hints(api_messages, self.config)
        _log_llm_request(api_messages_sent, self.tools, self.config)
        api_messages_sent = prompt_cache.prepare(api_messages_sent, self.config)
        t_start = time.monotonic()
        with turn_guards.temperature_override(self.config, self.st.repeat_temperature):
            call_kwargs = _build_call_kwargs(self.config)
        async with _gpu_slot(self.config):
            response = await self.client.chat.completions.create(
                messages=api_messages_sent,
                tools=self.tools if self.tools else None,
                **call_kwargs,
            )
        t_end = time.monotonic()
        reply.choice = response.choices[0]
        reply.msg = reply.choice.message
        reply.reasoning = getattr(reply.msg, "reasoning_content", None) or ""
        if self._usage_sink is not None:
            u = getattr(response, "usage", None)
            input_tokens = getattr(u, "prompt_tokens", 0) if u else _count_tokens_approx(api_messages)
            output_tokens = getattr(u, "completion_tokens", 0) if u else 0
            self._usage_sink({
                "input_tokens": input_tokens or 0,
                "cached_input_tokens": prompt_cache.extract_cached_tokens(u),
                "output_tokens": output_tokens or 0,
                "content_tokens": 0,
                "reasoning_tokens": 0,
                "tool_tokens": 0,
                "stream_seconds": max(1e-6, t_end - t_start),
                "gen_seconds": max(1e-6, t_end - t_start),
                "ttft": None,
            })
        if self.config.llm.cache_ttl > 0:
            mark_request(self.config.llm.base_url, self.config.llm.model)

    def _note_reply(self, reply: _Reply):
        """Log what came with the answer; token_watch may ask for a re-run."""
        reply.finish_reason = getattr(reply.choice, "finish_reason", None)
        if reply.finish_reason == "length" and self.cb.on_truncation is not None:
            self.cb.on_truncation()

        if reply.reasoning and self.side_log is not None:
            try:
                reply.reasoning_ref = self.side_log.append("reasoning.jsonl", {
                    "turn": self.turn_index,
                    "content": reply.reasoning,
                })
            except Exception as e:
                logger.warning("side_log append failed (reasoning): %s", e)
        # Per-token confidence rows (core/token_stats.py), referenced the same
        # way so the HTTP UI can replay them after a reload.
        if reply.token_stats and self.side_log is not None:
            from agent.core import token_stats as _token_stats
            try:
                reply.tokstats_ref = self.side_log.append(
                    _token_stats.SIDE_LOG_FILE, {"turn": self.turn_index, **reply.token_stats[-1]})
            except Exception as e:
                logger.warning("side_log append failed (tokstats): %s", e)

        # Scenario events on those rows (core/token_watch.py): announce, log,
        # then act — retry discards this call before it reaches history.
        self.st.watch_claim = None
        _watch_events = (reply.token_stats[-1].get("watch") or []) if reply.token_stats else []
        if self.st.watch_outcome is not None and reply.token_stats:
            # Evidence for later review: did the retry / note change anything?
            from agent.core import token_watch_diag as _twd
            _kinds = [e["kind"] for e in _watch_events]
            _twd.log({"type": "outcome", **self.st.watch_outcome,
                      "cleared": self.st.watch_outcome["kind"] not in _kinds,
                      "next_events": _kinds,
                      "next_tool_calls": len(reply.msg.tool_calls or []) if reply.msg is not None else None,
                      "temperature": self.config.llm.temperature})
            self.st.watch_outcome = None
        if _watch_events:
            from agent.core import token_watch as _tw
            if self.side_log is not None:
                try:
                    self.side_log.append(_tw.SIDE_LOG_FILE, {
                        "turn": self.turn_index, "tokstats_ref": reply.tokstats_ref,
                        "model": reply.token_stats[-1].get("model"), "events": _watch_events})
                except Exception as e:
                    logger.warning("side_log append failed (tokwatch): %s", e)
            for _ev in _watch_events:
                logger.warning("token_watch: %s (%s) %s → %s", _ev["kind"], _ev["severity"],
                               _ev["detail"], _ev["action"])
                self._phase("token_watch", f"{_ev['kind']} → {_ev['action']}: {_ev['detail']}")
            _rev = _tw.retry_event(_watch_events)
            if _rev is not None and self.st.watch_retries < int(getattr(self._watch_cfg, "max_retries", 0)):
                self.st.watch_retries += 1
                self.st.watch_temperature = _rev.get("temperature")
                self.st.watch_outcome = {"kind": _rev["kind"], "action": "retry",
                                  "session": self.session_id, "turn": self.turn_index}
                self._phase("token_watch_retry",
                       f"{_rev['kind']} — re-running call at T={self.st.watch_temperature} "
                       f"({self.st.watch_retries}/{self._watch_cfg.max_retries})")
                return _AGAIN
            _max_notes = int(getattr(self._watch_cfg, "max_notes", 0))
            _tev = _tw.note_event(_watch_events, "tool_doubt")
            if _tev is not None and self.st.watch_notes.get("tool_doubt", 0) < _max_notes:
                self.st.watch_tool_note = _tw.tool_doubt_note(_tev)
            _cev = _tw.note_event(_watch_events, "claim")
            if _cev is not None and self.st.watch_notes.get("claim", 0) < _max_notes:
                self.st.watch_claim = _cev
        return None

    @staticmethod
    def _tool_calls_of(reply: _Reply):
        tool_calls = reply.msg.tool_calls if reply.msg.tool_calls else None

        if not tool_calls and reply.msg.content:
            raw = _parse_raw_tool_calls(reply.msg.content)
            if raw:
                tool_calls = [_FakeToolCall(c["name"], c["arguments"]) for c in raw]
        return tool_calls

    async def _tool_round(self, tool_calls: list, reply: _Reply):
        """Run the calls of one answer and decide whether the turn goes on."""
        step = await self._vet_tool_calls(tool_calls, reply)
        if step is not None:
            return step
        self.st.length_continues = 0
        clean_content = _strip_tool_blocks(reply.msg.content or "") if reply.msg.content else None
        self.messages = self.messages + [reply.stamp({
            "role": "assistant",
            "content": clean_content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in tool_calls
            ],
        })]
        for tc in tool_calls:
            if self.cb.on_tool_call:
                self.cb.on_tool_call(tc.function.name, tc.function.arguments)
        parsed_args, purposes = turn_batch.parse_arguments(tool_calls, self.compaction_on)
        # `execute_tool` is passed in rather than imported by turn_batch so
        # this module's binding is the one that runs. *raw_results* are the
        # full, uncompacted outputs — persisted to the side-log so the UI can
        # fetch real tool I/O on demand even when context was compacted.
        results, raw_results, duration_map = await turn_batch.execute_batch(
            tool_calls, parsed_args, purposes, self.config, self.client,
            execute=execute_tool, compaction_on=self.compaction_on,
            side_log=self.side_log, turn_index=self.turn_index,
        )
        patched_results, read_guard_escalated, step = await self._apply_result_guards(
            tool_calls, results)
        if step is not None:
            return step
        errors = self._record_results(tool_calls, parsed_args, patched_results, raw_results, duration_map)
        # Results are paired with their calls now: a stop from here on
        # keeps the whole round rather than an assistant message whose
        # tool_calls have no answers.
        self._checkpoint_partial()
        step = await self._after_batch(tool_calls, errors, read_guard_escalated)
        if step is None:
            step = self._typed_ending(tool_calls, patched_results, clean_content)
        if step is not None:
            return step
        if self.st.watch_tool_note is not None:
            # After the tool results, so assistant tool_calls stay paired.
            self.st.watch_notes["tool_doubt"] = self.st.watch_notes.get("tool_doubt", 0) + 1
            self.messages = self.messages + [self._injected("token watch", self.st.watch_tool_note)]
            self.st.watch_tool_note = None
            self.st.watch_outcome = {"kind": "tool_doubt", "action": "note",
                              "session": self.session_id, "turn": self.turn_index}
        await self._compact_after_tools()
        self.st.justify_pending_content = None
        self.st.justify_messages_snapshot = None
        self.st.iter_count += 1
        self.st.total_iter_count += 1
        if self.cb.on_progress is not None:
            try:
                self.cb.on_progress(self.st.iter_count, self.max_iter if self.max_iter is not None else -1)
            except Exception:
                pass
        if self.stop_event is not None and self.stop_event.is_set():
            logger.info("run_turn: stop_event set after iteration %d, stopping", self.st.iter_count)
            note = "[stopped by user — type 'continue' to resume]"
            self.messages = self.messages + [{"role": "assistant", "content": note}]
            return "".join(self.st.content_parts + [note]), self.messages
        if self.max_iter is not None and self.st.iter_count >= self.max_iter:
            return await self._at_iteration_limit()
        self._check_confidence()
        return _AGAIN

    async def _vet_tool_calls(self, tool_calls: list, reply: _Reply):
        """Before anything runs: arguments cut off, or the same calls again."""
        # finish_reason == "length" means the server cut generation off at
        # the output-token cap: the model never emitted its own stop token.
        # A natural stop at the boundary is reported as "stop", not
        # "length", so this signal alone separates real truncation from a
        # turn that merely happened to end at the limit. When the cut also
        # broke a tool call's JSON (arguments end mid-string), the tool
        # would otherwise run with {} and report a confusing "missing
        # field" error that hides the real cause. Catch it here, before
        # parse_arguments degrades it, and ask the model to retry smaller —
        # the same budget as the llama.cpp server-side parse-error path.
        if (reply.finish_reason == "length"
                and self.st.toolparse_retry_count < 2
                and turn_batch.has_broken_arguments(tool_calls)):
            self.st.toolparse_retry_count += 1
            logger.warning("truncated tool call from model (attempt %d) — "
                           "asking for a shorter one", self.st.toolparse_retry_count)
            self._phase("tool_parse_retry", f"{self.st.toolparse_retry_count}/2")
            self.messages = self.messages + [{
                "role": "user",
                "content": (
                    "Your last tool call could not be executed: its JSON arguments "
                    "were cut off before the closing quote, which happens when the "
                    "response runs into the output-token limit. Send the call again "
                    "with a shorter argument — if you are writing a file, write it in "
                    "several smaller calls rather than one long one, and do not repeat "
                    "the same line many times."
                ),
                "_injected_kind": "tool retry",
            }]
            return _AGAIN
        if self.loop_detector is not None:
            triggered = turn_guards.observe_tool_calls(self.loop_detector, tool_calls)
            if triggered:
                summary = ", ".join(f"{n}×{c}" for n, _, c, _ in triggered)
                logger.warning("loop_guard: repeated tool calls detected: %s", summary)
                self._phase("loop_guard", summary)
                decision = False
                if self.cb.on_loop_detected is not None:
                    try:
                        res = self.cb.on_loop_detected(summary, max(c for _, _, c, _ in triggered))
                        if asyncio.iscoroutine(res):
                            res = await res
                        decision = bool(res)
                    except Exception:
                        logger.exception("on_loop_detected callback failed; stopping")
                if decision:
                    for _, sig, _, _ in triggered:
                        self.loop_detector.acknowledge(sig)
                else:
                    def _ack_triggered():
                        for _, _sig, _, _ in triggered:
                            self.loop_detector.acknowledge(_sig)
                    if self._try_escalate_loop_guard(_ack_triggered):
                        return _AGAIN
                    # Warn once before stopping. Ending the turn at the first
                    # trip lost productive sessions: models-test novel-lang-xl
                    # 2026-12-07, Qwen4 ran its all-files test a third time with
                    # no edit in between and the session ended with 6 of 8
                    # functions failing. The calls are not run; a second trip
                    # (the counts are kept) stops as before.
                    if not self.st.loop_warned:
                        self.st.loop_warned = True
                        logger.warning("loop_guard: first trip this turn — warning instead of stopping")
                        self._phase("loop_guard_warn", summary)
                        self.messages = self.messages + [
                            {"role": "assistant", "_source": "harness",
                             "content": markers.mark(_LOOP_WARN_PLACEHOLDER)},
                            self._injected("loop guard", _LOOP_WARN_NOTE.format(summary=summary),
                                      _nudged=True),
                        ]
                        return _AGAIN
                    note = markers.mark(turn_guards.loop_guard_stop_note(summary, triggered))
                    self.messages = self.messages + [{"role": "assistant", "content": note,
                                            "_source": "harness"}]
                    return "".join(self.st.content_parts + [note]), self.messages
        return None

    async def _apply_result_guards(self, tool_calls: list, results: list[str]):
        """(results as the model will read them, read guard escalated?, step)."""
        patched_results: list[str] = []
        _read_guard_escalated = False
        for tc, result in zip(tool_calls, results):
            if tc.function.name == "read_file":
                result, stop_note = turn_guards.patch_read_file_result(
                    tc, result, self.st.read_path_counts,
                    _READ_PATH_WARN_THRESHOLD, _READ_PATH_STOP_THRESHOLD,
                    self.st.read_advance,
                )
                if stop_note is not None and not _read_guard_escalated:
                    def _clear_read_counts():
                        try:
                            a = json.loads(tc.function.arguments or "{}")
                        except Exception:
                            a = {}
                        rpath = str(a.get("path", ""))
                        for k in [k for k in list(self.st.read_path_counts)
                                  if isinstance(k, tuple) and k and k[0] == rpath]:
                            self.st.read_path_counts.pop(k, None)
                        self.st.read_advance.pop(rpath, None)
                    # The assistant tool_calls message is already in history
                    # here, so tool results must be appended before any user
                    # note — escalate now, note lands after the result loop.
                    if self._try_escalate_loop_guard(_clear_read_counts, inject_note=False):
                        _read_guard_escalated = True
                    else:
                        # Answer every call of this batch before stopping:
                        # an assistant tool_calls message left without its
                        # tool results is rejected by strict servers
                        # (llama.cpp: "Cannot continue an assistant message
                        # that contains tool calls") on the next request.
                        done = patched_results + [result]
                        for _tc, _r in zip(tool_calls, done + list(results[len(done):])):
                            self.messages.append(_tool_result_message(_tc.id, _r))
                        self.messages = self.messages + [{"role": "assistant", "content": stop_note}]
                        return patched_results, False, ("".join(self.st.content_parts + [stop_note]), self.messages)
            elif tc.function.name == "edit_file":
                result = turn_guards.patch_edit_file_result(
                    tc, result, self.st.read_path_counts, self.st.edit_file_fails, _EDIT_FILE_FAIL_THRESHOLD,
                    self.st.read_advance,
                )
            patched_results.append(result)
        if getattr(self.loop_cfg, "identical_repeat_error", True):
            patched_results, _repeated, self.st.prev_round_results = turn_guards.flag_identical_repeats(
                tool_calls, patched_results, self.st.prev_round_results,
            )
            if _repeated:
                _bump = float(getattr(self.loop_cfg, "repeat_temperature", 0.0) or 0.0)
                self.st.repeat_temperature = _bump if _bump > 0 else None
                logger.warning("repeat_guard: identical call+result aborted: %s (next temperature %s)",
                               ", ".join(_repeated), self.st.repeat_temperature)
                self._phase("repeat_guard", ", ".join(_repeated))
        # File-scoped diagnostics on the files this batch just edited, folded
        # into the results before they enter history — the model reads the
        # breakage on its next step instead of at end-of-turn verify time.
        _diag_calls = [tc for tc in tool_calls if tc.function.name in MUTATING_TOOLS]
        if _diag_calls:
            try:
                patched_results = await diagnostics.annotate(
                    tool_calls, patched_results, self.config,
                )
            except Exception:
                logger.exception("diagnostics.annotate failed")
        return patched_results, _read_guard_escalated, None

    def _record_results(self, tool_calls: list, parsed_args: list, patched_results: list[str],
                        raw_results: list[str], duration_map: dict) -> int:
        """Append the results to history, log and announce them. Returns the errors."""
        from agent import prompt_compiler
        _batch_errs = 0
        # What the model will actually read, after the guards annotated it.
        self.st.delivered_results, self.st.raw_results = list(patched_results), list(raw_results)
        for i, (tc, result) in enumerate(zip(tool_calls, patched_results)):
            self.messages.append(_tool_result_message(tc.id, result))
            ok = True
            try:
                parsed = json.loads(result)
                if isinstance(parsed, dict) and "error" in parsed:
                    ok = False
            except Exception:
                pass
            if ok and tc.function.name in MUTATING_TOOLS:
                self.st.dirty = True
                if self.loop_detector is not None:
                    self.loop_detector.note_mutation()
            # Persist full tool I/O to the side-log at execution time so the
            # UI can show what each tool (web_search, …) was called with and
            # what it returned — fetched on demand, never in live context.
            if self.side_log is not None:
                try:
                    self.side_log.append("tool_calls.jsonl", {
                        "turn": self.turn_index,
                        "tool_call_id": tc.id,
                        "tool": tc.function.name,
                        "arguments": parsed_args[i],
                        "result": raw_results[i],
                        "delivered": self._delivered(i),
                        "ok": ok,
                        "duration_ms": round(duration_map.get(i, 0.0), 1),
                    })
                except Exception as e:
                    logger.warning("side_log append failed (tool_call): %s", e)
            try:
                prompt_compiler.record_call(ok, self.config)
            except Exception:
                logger.exception("prompt_compiler.record_call failed")
            turn_errors.record_model_capability(self.config, ok, result)
            if self.confidence_monitor is not None:
                self.confidence_monitor.observe_result(result, is_error=not ok)
            if not ok:
                _batch_errs += 1
            if self.cb.on_tool_result is not None:
                try:
                    self.cb.on_tool_result(tc.function.name, ok)
                except Exception:
                    logger.exception("on_tool_result callback failed")
            # Same record the side-log keeps, handed to the UI live so it
            # can show what a call actually returned instead of only that
            # it returned. Result text is the caller's to truncate.
            if self.cb.on_tool_record is not None:
                try:
                    self.cb.on_tool_record({
                        "turn": self.turn_index,
                        "tool_call_id": tc.id,
                        "tool": tc.function.name,
                        "arguments": parsed_args[i],
                        "result": raw_results[i],
                        "delivered": self._delivered(i),
                        "ok": ok,
                        "duration_ms": round(duration_map.get(i, 0.0), 1),
                    })
                except Exception:
                    logger.exception("on_tool_record callback failed")
        return _batch_errs

    async def _after_batch(self, tool_calls: list, _batch_errs: int, _read_guard_escalated: bool):
        """Guards that look at the finished batch: error streak, repeated reads."""
        # Error-streak guard: when every tool call in an iteration fails for
        # several iterations in a row (e.g. a rate-limited backend erroring
        # on each retry, with the model rephrasing arguments so the loop
        # detector's exact-signature match never fires), hard-stop the turn
        # instead of burning iterations on a dead backend.
        if tool_calls and _batch_errs == len(tool_calls):
            self.st.error_streak += 1
        else:
            self.st.error_streak = 0
        _streak_max = int(getattr(self.loop_cfg, "error_streak_threshold", 4))
        if _streak_max > 0 and self.st.error_streak >= _streak_max:
            logger.warning("error_guard: %d consecutive all-error tool rounds — stopping turn", self.st.error_streak)
            self._phase("error_guard", f"{self.st.error_streak} failed rounds")
            note = markers.mark(
                f"[error guard: tools failed in {self.st.error_streak} consecutive rounds — "
                f"the backend may be down or rate-limited. Stopping; type 'continue' to retry.]")
            self.messages = self.messages + [{"role": "assistant", "content": note,
                                    "_source": "harness"}]
            return "".join(self.st.content_parts + [note]), self.messages

        if self.st.read_path_counts and max(self.st.read_path_counts.values()) >= 3:
            _hd = await self._turn_health("repeat_read")
            if _hd is not None and _hd.action == "stop":
                self.messages = self.messages + [{"role": "assistant", "content": markers.mark(_hd.text),
                                        "_source": "harness"}]
                return "".join(self.st.content_parts + [_hd.text]), self.messages
            if _hd is not None and _hd.action == "escalate":
                self._try_escalate_loop_guard(self.st.read_path_counts.clear)

        if _read_guard_escalated:
            # Tool results are paired up now; deliver the escalation note and
            # fall through to compaction/iteration bookkeeping as usual.
            self.messages = self.messages + [self._loop_guard_escalation_note()]
        return None

    def _typed_ending(self, tool_calls: list, patched_results: list[str], clean_content: str | None):
        """A turn signal or no_tool_needed among the calls ends the turn."""
        # Typed turn signals (axis B): a signal-tool call ends the turn. We
        # surface a canonical ">>>KIND: payload" line in the returned response
        # so the meta-loop's parse_signal() drives the next step, while the
        # conversation history stays clean (the >>> text never enters it).
        # The regex form remains a fallback for models still emitting markers.
        if self._ts_cfg is None or getattr(self._ts_cfg, "enabled", True):
            from agent.tools.turn_signals import extract_signal_line
            _sig_line = extract_signal_line(tool_calls, patched_results)
            if _sig_line:
                _base = (clean_content or "").strip()
                _resp = f"{_base}\n{_sig_line}" if _base else _sig_line
                return "".join(self.st.content_parts + [_resp]), self.messages

        # `no_tool_needed` is the typed form of the NO_TOOL_NEEDED: sentinel
        # below: the model asserts its prose answer stands. It is not a turn
        # signal — no >>> token, nothing for the meta-loop — so it ends the
        # turn with the content as written. Measured on ornith-1.0-35B: under
        # `tool_choice: "required"` the model returns the SAME prose it gives
        # under "auto" (420 chars both) and adds this call, so making every
        # response class a tool costs no explanation.
        from agent.tools.turn_signals import extract_no_tool_reason
        _no_tool_reason = extract_no_tool_reason(tool_calls, patched_results)
        if _no_tool_reason is not None:
            self._phase("no_tool_needed", _no_tool_reason[:80])
            _base = (clean_content or "").strip()
            if _base:
                return "".join(self.st.content_parts + [_base]), self.messages
            # No prose to stand on. The reason is protocol text ("answered
            # directly in prose without needing file operations") — handing it
            # over as the answer gives the user meta-commentary instead of an
            # answer, and leaks the internal justification channel. Let the
            # loop run once more so the model can actually answer; the signal
            # path has the same shape, except its >>> line is stripped from
            # history by the meta-loop and this one has nothing to strip.
            self.st.no_tool_empty += 1
            if self.st.no_tool_empty >= 2:
                logger.warning("no_tool_needed called twice with no content — "
                               "ending the turn rather than looping")
                note = ("[no_tool_needed was called without an answer twice; "
                        "the turn is ending. Ask again if you still need one.]")
                self.messages = self.messages + [{"role": "assistant", "content": note}]
                return "".join(self.st.content_parts + [note]), self.messages
            self.messages = self.messages + [self._injected(
                "no_tool_empty",
                "You called no_tool_needed but wrote no answer. Write the answer "
                "as prose now; call no_tool_needed again alongside it.",
                _nudged=True)]
            return _AGAIN
        return None

    async def _compact_after_tools(self) -> None:
        token_est = _count_tokens_approx(self.messages)
        self._notify_ctx(token_est)
        # Same trigger as the pre-flight check, so compaction does not fire
        # at a different number depending on where in the turn it is tested.
        token_threshold = compaction_trigger_budget(
            self.config, self.confidence_monitor.signal() if self.confidence_monitor else None)
        msg_threshold = compaction_message_cap(self.config)

        if token_est > token_threshold or len(self.messages) > msg_threshold:
            self._phase("compact", f"post-tool at {token_est} tokens")
            self.messages = await compact(self.messages, self.config, self.client, facts_store=self.facts_store, turn_index=self.turn_index, project_memory_store=self.project_memory_store, session_id=self.session_id)
            context_state.note_compaction()
            self._phase("compact_done", f"{_count_tokens_approx(self.messages)} tokens")

    async def _at_iteration_limit(self):
        """max_iterations reached: check the goal if there is one, else stop."""
        if self.goal is not None:
            if self.st.total_iter_count >= self.goal_max_iter:
                logger.warning("run_turn: goal_max_iterations=%d reached without achieving goal", self.goal_max_iter)
                note = f"[goal ceiling {self.goal_max_iter} reached — goal not yet achieved: {self.goal}]"
                self.messages = self.messages + [{"role": "assistant", "content": note}]
                return "".join(self.st.content_parts + [note]), self.messages
            if self.goal.startswith("$"):
                shell_cmd = self.goal[1:].strip()
                self._phase("goal_check", f"shell: {shell_cmd[:60]}")
                # Sandboxed like hooks: the check runs project code
                # the agent may have written. No sandbox → not met.
                try:
                    _res = await asyncio.to_thread(
                        _runner.run_shell, shell_cmd,
                        network=_runner.config_network(self.config),
                    )
                    ret = _res.returncode if not _res.timed_out else 1
                except Exception as _e:
                    ret = 1
                    logger.warning("goal shell check failed to run: %s", _e)
                if ret == 0:
                    logger.info("run_turn: shell goal achieved after %d iterations", self.st.total_iter_count)
                    note = f"[goal achieved after {self.st.total_iter_count} iterations: {self.goal}]"
                    self.messages = self.messages + [{"role": "assistant", "content": note}]
                    return "".join(self.st.content_parts + [note]), self.messages
                check_msg = self._injected("goal check", f"[goal check] Shell command returned non-zero (not yet done): {shell_cmd}\nContinue working toward the goal.")
            else:
                check_msg = self._injected("goal check", f"[goal check] Your current goal is: {self.goal}\nHave you fully achieved it? If yes, summarize what was done and stop calling tools. If not, continue working.")
            self.messages = self.messages + [check_msg]
            self.st.iter_count = 0
            return _AGAIN
        logger.warning("run_turn: reached max_iterations=%d, stopping tool loop", self.max_iter)
        note = f"[iteration limit {self.max_iter} reached — type 'continue' to keep going]"
        self.messages = self.messages + [{"role": "assistant", "content": note}]
        return "".join(self.st.content_parts + [note]), self.messages

    def _check_confidence(self) -> None:
        """Non-converging tool use: tell the model, and try a stronger one once."""
        if self.confidence_monitor is None:
            return
        self.confidence_monitor.tick_iter()
        conf_sig = self.confidence_monitor.should_intervene()
        if conf_sig.triggered:
            logger.warning(
                "confidence_guard: non-convergence score=%.2f err=%.0f%% null=%.0f%% "
                "dup=%.0f%% calls/iter=%.1f tok/iter=%.0f",
                conf_sig.score, conf_sig.error_rate * 100,
                conf_sig.null_rate * 100, conf_sig.dup_rate * 100,
                conf_sig.tool_call_rate, conf_sig.token_usage_rate,
            )
            self._phase("confidence_guard", f"score={conf_sig.score:.2f}")
            if self.side_log is not None:
                try:
                    self.side_log.append("confidence_guard.jsonl", {
                        "turn": self.turn_index,
                        "iter": self.st.iter_count,
                        "score": conf_sig.score,
                        "error_rate": conf_sig.error_rate,
                        "null_rate": conf_sig.null_rate,
                        "dup_rate": conf_sig.dup_rate,
                        "tool_call_rate": conf_sig.tool_call_rate,
                        "token_usage_rate": conf_sig.token_usage_rate,
                        "waste_rate": round(conf_sig.waste_rate, 3),
                        "schema_error_share": conf_sig.schema_error_share,
                    })
                except Exception as _e:
                    logger.warning("side_log append failed (confidence_guard): %s", _e)
            intervention = ConfidenceMonitor.intervention_message(conf_sig)
            self.messages = self.messages + [self._injected("confidence guard", intervention, _confidence_guard=True)]
            self.confidence_monitor.acknowledge()
            # auto-tier: a stuck fast model escalates to the strong model
            # for the rest of this turn (next turn reverts to fast).
            # Malformed-call failures are exempt: a costlier model does
            # not fix missing arguments or broken argument JSON, so the
            # schema reminder above is the whole intervention.
            _schema_bound = conf_sig.schema_bound
            if _schema_bound:
                logger.warning(
                    "auto-tier: escalation skipped — %.0f%% of failures are "
                    "malformed tool calls, not non-convergence",
                    conf_sig.schema_error_share * 100,
                )
            if not self.st.tier_escalated and not _schema_bound:
                try:
                    from agent.core.model_tier import escalate_mid_turn
                    _new_client = escalate_mid_turn(self.config)
                    if _new_client is not None:
                        self.client = _new_client
                        self.st.tier_escalated = True
                        self._phase("tier_escalate", f"-> {self.config.llm.model}")
                        logger.warning("auto-tier: escalated to strong model '%s' mid-turn (confidence)", self.config.llm.model)
                except Exception as _e:
                    logger.warning("auto-tier mid-turn escalation failed: %s", _e)

    async def _final_answer(self, reply: _Reply):
        """An answer without tool calls: continue, nudge, check or accept it."""
        content = reply.msg.content or ""
        already_nudged = self.st.nudge_count > 0
        fallback_enabled = bool(self.config.llm.narration_fallback)

        # Check if agent justified skipping tools in response to a justify prompt
        if self.st.justify_pending_content is not None:
            if content.strip().startswith(_NO_TOOL_SENTINEL):
                self._phase("no_tool_justified", content.strip().split("\n", 1)[0])
                # _justify_messages_snapshot already contains the original response as assistant;
                # just collapse/merge and return it without the justify exchange
                msgs_final = _collapse_tool_rounds(self.st.justify_messages_snapshot, side_log=self.side_log, turn_id=self.turn_index)
                msgs_final = _merge_consecutive_assistants(msgs_final)
                if self._late_input():
                    self.st.content_parts += [self.st.justify_pending_content, "\n\n"]
                    self.messages = msgs_final
                    self.st.justify_pending_content = None
                    self.st.justify_messages_snapshot = None
                    self.st.nudge_count = 0
                    return _AGAIN
                return "".join(self.st.content_parts + [self.st.justify_pending_content]), msgs_final
            # Agent didn't justify — fall through to hard nudge below
            self.st.justify_pending_content = None
            self.st.justify_messages_snapshot = None

        # A fabricated call (tag, pseudo-tag or "[tool] name(...) → result" line)
        # states a result that never happened, so one nudge is not enough: a
        # degenerating model repeats the fabrication and, with the single-nudge
        # gate, its invented output was returned as the answer. Re-nudge those up
        # to MAX_NUDGES; plain narration keeps the one-shot gate.
        _fabricated_call = (
            _has_unexecuted_agent_exec(content)
            or _has_pseudo_tool_tag(content)
            or _has_fake_tool_summary(content)
            or _has_harness_marker(content)
        )
        # Cut off at the output limit: ask for the rest. The request has to end in a
        # user message — a trailing assistant one is dropped before the call
        # (normalize_api_messages), and the model then wrote the same reply again,
        # without a limit. Ahead of the nudges, which would ask half an answer to
        # justify itself.
        _cut_off = (reply.finish_reason == "length" and bool(content.strip()) and not _fabricated_call
                    and (already_nudged or not fallback_enabled
                         or not _is_narrating_tool_use(content)))
        if _cut_off and self.st.length_continues < _MAX_LENGTH_CONTINUES:
            self.st.length_continues += 1
            logger.info("run_turn: finish_reason=length, auto-continuing %d/%d",
                        self.st.length_continues, _MAX_LENGTH_CONTINUES)
            self._phase("auto_continue", f"finish_reason=length {self.st.length_continues}/{_MAX_LENGTH_CONTINUES}")
            self.st.content_parts.append(content)
            self.messages = self.messages + [
                reply.stamp({"role": "assistant", "content": content}),
                self._injected("cut off", _LENGTH_CONTINUE_NOTE, _nudged=True),
            ]
            return _AGAIN

        if (fallback_enabled and not _cut_off
                and (self.st.iter_count == 0 or _is_narrating_tool_use(content) or _fabricated_call)
                and (not already_nudged or _fabricated_call) and self.st.nudge_count < _MAX_NUDGES):
            return await self._nudge(content, _fabricated_call, reply)

        if fallback_enabled and already_nudged and (not content.strip() or _is_narrating_tool_use(content)):
            applied = await apply_code_from_history_gated(self.messages, self.cb.on_tool_call, self.config, side_log=self.side_log, turn_id=self.turn_index)
            if applied:
                human, summary = applied
                self.messages = self.messages + [summary, {"role": "assistant", "content": human}]
                return human, self.messages

        if not content.strip():
            logger.warning("run_turn: model returned empty/blank response (finish_reason=%r)", reply.finish_reason)
        if (_has_unexecuted_agent_exec(content) or _has_pseudo_tool_tag(content)
                or _has_fake_tool_summary(content) or _has_harness_marker(content)):
            # Nudges exhausted (or fallback disabled) and the tag survived:
            # it never executed, so don't show its fabricated result as fact
            # or store it verbatim where future turns would imitate it.
            logger.warning("run_turn: unexecuted tool tag in final content — replacing with marker")
            content = _mark_unexecuted_agent_exec(content)

        # Final-answer check (classify.answer_check): does this reply answer the
        # request from what actually ran? A fabricated-call or echoed-template
        # reply is re-prompted once and never enters history — kept, it is the
        # example the next reply copies.
        if content.strip():
            _ac = await self._answer_check(content)
            if _ac is not None and _ac.action == "retry":
                self.st.answer_retried = True
                self.messages = self.messages + [
                    reply.stamp({"role": "assistant", "_source": "harness",
                                     "content": markers.mark(
                                         _ANSWER_DISCARDED.format(label=_ac.verdict.label))}),
                    self._injected("answer check", _ac.text, _nudged=True),
                ]
                return _AGAIN

        # Invented specifics (token_watch claim → note): keep the answer, ask the
        # model to verify or hedge them, and let the next answer replace it.
        if content.strip() and self.st.watch_claim is not None:
            from agent.core import token_watch as _tw
            self.st.watch_notes["claim"] = self.st.watch_notes.get("claim", 0) + 1
            self.messages = self.messages + [
                reply.stamp({"role": "assistant", "content": content}),
                self._injected("token watch", _tw.claim_note(self.st.watch_claim), _nudged=True),
            ]
            self.st.watch_claim = None
            self.st.watch_outcome = {"kind": "claim", "action": "note",
                              "session": self.session_id, "turn": self.turn_index}
            return _AGAIN

        if _cut_off:
            logger.warning("run_turn: reply still cut off after %d continuations", self.st.length_continues)
            content += (f"\n\n[reply cut off at the output limit after {self.st.length_continues} "
                        f"continuations — type 'continue' to keep going]")
        self.st.content_parts.append(content)
        self.messages = self.messages + [reply.stamp({"role": "assistant", "content": content})]
        self.messages = _collapse_tool_rounds(self.messages, side_log=self.side_log, turn_id=self.turn_index)
        self.messages = _merge_consecutive_assistants(self.messages)

        if (self.st.dirty and self.verify_cfg.enabled and self.verify_cfg.command
                and self.st.verify_attempts < self.verify_cfg.max_attempts):
            step = await self._verify()
            if step is not None:
                return step

        if self._late_input():
            self.st.content_parts.append("\n\n")
            self.st.nudge_count = 0
            return _AGAIN
        return "".join(self.st.content_parts), self.messages

    async def _nudge(self, content: str, _fabricated_call: bool, reply: _Reply):
        """No tool was called where one was due: ask for it, or for a reason."""
        messages_with_current = self.messages + [reply.stamp({"role": "assistant", "content": content})]
        applied = await apply_code_from_history_gated(messages_with_current, self.cb.on_tool_call, self.config, side_log=self.side_log, turn_id=self.turn_index)
        if applied:
            human, summary = applied
            self.messages = messages_with_current + [summary, {"role": "assistant", "content": human}]
            return f"{content}\n\n{human}", self.messages
        if self.st.iter_count == 0 and not _is_narrating_tool_use(content) and content.strip():
            # Plain text response with no tool calls and no narration — ask agent to justify
            self._phase("nudge_justify", "no tool call; asking agent to justify")
            if self.cb.on_tool_call:
                self.cb.on_tool_call("⟳ justify", "")
            self.st.justify_pending_content = content
            self.st.justify_messages_snapshot = messages_with_current
            self.messages = messages_with_current
            justify_msg = {
                "role": "user",
                "content": (
                    f"You responded without calling any tool. "
                    f"If no tool was needed (e.g. this is a question or conversational response), "
                    f"reply with exactly: {_NO_TOOL_SENTINEL} <one-line reason>. "
                    f"Otherwise call the appropriate tool now."
                ),
                "_nudged": True,
            }
            self.messages = self.messages + [justify_msg]
            self.st.nudge_count += 1
            return _AGAIN
        self._phase("nudge", "model narrated; re-prompting")
        if self.cb.on_tool_call:
            self.cb.on_tool_call("⟳ nudge", "")
        self.messages = messages_with_current
        if _fabricated_call:
            # Keep the marker, not the fabrication: a verbatim fake
            # "[tool] x(...) → result" line left in history is the example
            # the next round copies (observed: 10 violations in one session).
            self.messages = self.messages[:-1] + [reply.stamp(
                {"role": "assistant", "content": _mark_unexecuted_agent_exec(content)})]
            # Repeat offender (this turn or earlier ones): let the classifier
            # decide whether another nudge can still help.
            if self.st.nudge_count >= 1 or any(m.get("_injected_kind") == _TEXT_CALL_KIND for m in self.messages):
                _hd = await self._turn_health("text_call")
                if _hd is not None and _hd.action == "stop":
                    self.messages = self.messages + [{"role": "assistant", "content": markers.mark(_hd.text),
                                           "_source": "harness"}]
                    return "".join(self.st.content_parts + [_hd.text]), self.messages
                if _hd is not None and _hd.action == "escalate":
                    self._try_escalate_loop_guard(lambda: None)
            nudge_text = self._text_call_nudge(content, self.messages)
            nudge_kind = _TEXT_CALL_KIND
        else:
            nudge_text = "Call the tool now. Do not describe it, execute it."
            nudge_kind = "nudge"
        nudge = self._injected(nudge_kind, nudge_text, _nudged=True)
        self.messages = self.messages + [nudge]
        self.st.nudge_count += 1
        return _AGAIN

    async def _verify(self):
        """Run the project's verify command; a failure sends the model back to work."""
        self._phase("verify", f"running: {self.verify_cfg.command[:60]}")
        loop = asyncio.get_running_loop()
        rc, output = await loop.run_in_executor(
            None, _run_verify_command, self.verify_cfg.command, self.config.tools.working_dir, self.verify_cfg.timeout_s,
        )
        if rc == 0:
            self.st.dirty = False
            self._phase("verify_ok", "")
        else:
            self.st.verify_attempts += 1
            tail = output[-self.verify_cfg.max_output_chars:]
            logger.warning("verify: '%s' failed (exit %d), attempt %d/%d",
                           self.verify_cfg.command, rc, self.st.verify_attempts, self.verify_cfg.max_attempts)
            self._phase("verify_fail", f"attempt {self.st.verify_attempts}/{self.verify_cfg.max_attempts}")
            note = (
                f"[verify] `{self.verify_cfg.command}` failed (exit {rc}). "
                f"Fix the failures before finishing. Output (tail):\n{tail}"
            )
            # auto-tier: if a fix round remains, escalate to the strong model
            # so it performs the fix. One escalation per turn (shared flag).
            if (self.st.verify_attempts < self.verify_cfg.max_attempts
                    and self.config.auto_tier.enabled and self.config.auto_tier.escalate_on_verify_fail
                    and not self.st.tier_escalated):
                try:
                    from agent.core.model_tier import escalate_mid_turn
                    _new_client = escalate_mid_turn(self.config, reason="verify")
                except Exception as _e:
                    _new_client = None
                    logger.warning("auto-tier verify escalation failed: %s", _e)
                if _new_client is not None:
                    self.client = _new_client
                    self.st.tier_escalated = True
                    self._phase("tier_escalate", f"verify -> {self.config.llm.model}")
                    logger.warning("auto-tier: escalated to strong model '%s' mid-turn (verify fail)", self.config.llm.model)
                    note += f"\n[switching to a stronger model ({self.config.llm.model}) for this fix round.]"
            self.messages = self.messages + [self._injected("verify", note)]
            if self.st.verify_attempts < self.verify_cfg.max_attempts:
                return _AGAIN
            self.st.content_parts.append(
                f"\n\n[verify still failing after {self.st.verify_attempts} attempt(s): "
                f"`{self.verify_cfg.command}` exit {rc}]"
            )
        return None

    # ── Failures of the request ─────────────────────────────────────────────

    def _on_stall(self, e: StreamStalledError):
        # Backend wedged mid-stream (e.g. a GPU/HSA lost-wakeup on the
        # llama.cpp side). The stream was already closed, freeing the server
        # slot; retry the same request a bounded number of times before
        # surfacing the failure.
        max_stall_retries = max(0, int(getattr(self.config.llm, "stream_stall_retries", 1)))
        if self.st.stall_retry_count < max_stall_retries:
            self.st.stall_retry_count += 1
            logger.warning("%s — retry %d/%d", e, self.st.stall_retry_count, max_stall_retries)
            self._phase("stall_retry", f"{self.st.stall_retry_count}/{max_stall_retries}")
            return _AGAIN
        logger.error("%s — giving up after %d retries", e, max_stall_retries)
        turn_errors.record_model_outcome(self.config, "failure")
        raise

    async def _on_bad_request(self, e: BadRequestError):
        err_detail = turn_errors.error_body(e)
        if err_detail.get("type") == "exceed_context_size_error":
            server_ctx = err_detail.get("n_ctx")
            # An endpoint answering with a context window far below what this
            # entry is configured for is not serving the model we expect: a
            # llama.cpp box waking from suspend, or a router that loaded a
            # default/wrong preset, reports a tiny n_ctx. The fixed
            # system+tools preamble cannot be compacted below that floor, so
            # retrying here loops forever against an effectively-unavailable
            # model. Detect it and fail over instead.
            expected_ctx = _active_entry_ctx(self.config)
            degraded = bool(server_ctx and expected_ctx and server_ctx < expected_ctx // 2)
            if server_ctx and server_ctx < self.config.llm.ctx_window:
                logger.warning("Server reports ctx_window=%d, config had %d — adjusting", server_ctx, self.config.llm.ctx_window)
                self.config.llm.ctx_window = server_ctx
            self.st.ctx_shrink_count += 1
            logger.warning("Context size exceeded (%s), compacting and retrying...", err_detail.get("message", ""))
            self._phase("compact", "context exceeded, retrying")
            old_count = _count_tokens_approx(self.messages)
            self.messages = await compact(self.messages, self.config, self.client, facts_store=self.facts_store, turn_index=self.turn_index, project_memory_store=self.project_memory_store, session_id=self.session_id)
            context_state.note_compaction()
            if _count_tokens_approx(self.messages) >= old_count:
                self.messages = _truncate_large_messages(self.messages, self.budget)
            token_est = _count_tokens_approx(self.messages)
            self.budget = compaction_trigger_budget(
                self.config,
                self.confidence_monitor.signal() if self.confidence_monitor else None)
            if token_est > self.budget:
                self.messages = _truncate_large_messages(self.messages, self.budget)
            # Compaction cannot shrink the request below the server's window
            # (degraded endpoint, or still over budget after truncation, or
            # we have already tried compacting twice). The model is
            # unavailable at the window we need — cool the endpoint down and
            # fail over, exactly like model-not-found.
            if degraded or token_est > self.budget or self.st.ctx_shrink_count > 2:
                turn_errors.record_model_outcome(self.config, "failure")
                turn_errors.mark_endpoint_cooldown(self.config)
                fcfg = getattr(self.config, "failover", None)
                if (fcfg is not None and fcfg.enabled
                        and self.st.failover_count < max(1, int(fcfg.max_retries))):
                    new_client = turn_errors.try_failover(self.config)
                    if new_client is not None:
                        self.client = new_client
                        self.st.failover_count += 1
                        self.st.ctx_shrink_count = 0
                        self._phase("failover", f"endpoint ctx too small → {self.config.llm.model}")
                        logger.warning(
                            "failover: endpoint ctx window %s too small "
                            "(expected ~%s) — model unavailable, retrying on '%s'",
                            server_ctx, expected_ctx or "?", self.config.llm.model)
                        return _AGAIN
                # No failover target. If the request now fits the degraded
                # window, soldier on rather than killing a turn that can
                # still complete; otherwise surface the no-model state.
                if token_est > self.budget:
                    turn_errors.clear_endpoint_cooldown(self.config)
                    raise turn_errors.no_usable_model_error(
                        self.config, e,
                        reason=(f"endpoint {self.config.llm.base_url} serves context window "
                                f"{server_ctx} (expected ~{expected_ctx or '?'}); the request "
                                f"does not fit even compacted and no other model could take "
                                f"over — the model may be unavailable (box asleep / wrong "
                                f"preset loaded)")) from e
                turn_errors.clear_endpoint_cooldown(self.config)
            return _AGAIN
        if _is_model_not_found(e):
            # The endpoint is up but serves no such model (a router whose
            # aliases changed, a renamed preset). Pointing every retry at a
            # model that cannot exist is an availability failure, not a
            # content one — cool the pair down and fail over (or surface the
            # recoverable no-model state) instead of crash-reporting it.
            turn_errors.record_model_outcome(self.config, "failure")
            turn_errors.mark_endpoint_cooldown(self.config)
            fcfg = getattr(self.config, "failover", None)
            if (fcfg is not None and fcfg.enabled
                    and self.st.failover_count < max(1, int(fcfg.max_retries))):
                new_client = turn_errors.try_failover(self.config)
                if new_client is not None:
                    self.client = new_client
                    self.st.failover_count += 1
                    self._phase("failover", f"model not found → {self.config.llm.model}")
                    logger.warning("failover: model not found (%s) — retrying on '%s'",
                                   e, self.config.llm.model)
                    return _AGAIN
            raise turn_errors.no_usable_model_error(
                self.config, e,
                reason=(f"endpoint {self.config.llm.base_url} does not serve model "
                        f"'{self.config.llm.model}' (and no other model could take over)")) from e
        raise

    async def _on_rate_limit(self, e: RateLimitError):
        # HTTP 429 from the endpoint (common on free/shared tiers). Wait and
        # retry a bounded number of times, honoring Retry-After when present;
        # once exhausted, degrade to the local model like a remote outage.
        # Put this (endpoint, model) on cooldown so tier ladders and
        # escalation stop picking it while it rejects requests.
        turn_errors.record_model_outcome(self.config, "rate_limited")
        retry_after = turn_errors.retry_after_seconds(e)
        daily = turn_errors.is_daily_quota_429(e, retry_after)
        # A per-day free-tier exhaustion won't clear in minutes — cool the
        # endpoint down until its reset (Retry-After) or 6h, so tier
        # ladders/escalation stop hammering a model that's out for the day.
        turn_errors.mark_endpoint_cooldown(
            self.config, max(retry_after, 21600.0) if daily else 300.0)
        max_rl = max(0, int(getattr(self.config.llm, "rate_limit_retries", 3)))
        if daily:
            # Backing off seconds is pointless against a daily cap — go
            # straight to failover (or surface if none available).
            logger.warning("daily free-tier limit hit (429) on %s/%s — skipping "
                           "backoff, failing over", self.config.llm.base_url, self.config.llm.model)
            self._phase("rate_limit", "429 daily limit — failing over")
        elif self.st.rate_limit_count < max_rl:
            self.st.rate_limit_count += 1
            delay = min(120.0, max(retry_after, 5.0 * (2 ** (self.st.rate_limit_count - 1))))
            logger.warning("rate limited (429) — waiting %.0fs, retry %d/%d", delay, self.st.rate_limit_count, max_rl)
            self._phase("rate_limit", f"429 — wait {delay:.0f}s ({self.st.rate_limit_count}/{max_rl})")
            # Sleep in 1s slices so a user stop request lands promptly.
            waited = 0.0
            while waited < delay:
                if self.stop_event is not None and self.stop_event.is_set():
                    note = "[stopped by user during rate-limit wait]"
                    self.messages = self.messages + [{"role": "assistant", "content": note}]
                    return "".join(self.st.content_parts + [note]), self.messages
                step = min(1.0, delay - waited)
                await asyncio.sleep(step)
                waited += step
            return _AGAIN
        fcfg = getattr(self.config, "failover", None)
        if (fcfg is not None and fcfg.enabled
                and self.st.failover_count < max(1, int(fcfg.max_retries))):
            new_client = turn_errors.try_failover(self.config)
            if new_client is not None:
                self.client = new_client
                self.st.failover_count += 1
                self._phase("failover", f"rate limited → {self.config.llm.model}")
                logger.warning("failover: rate limit persists (%s) — retrying on '%s'", e, self.config.llm.model)
                return _AGAIN
        # Nothing self-hosted to degrade to: surface a recoverable "no model"
        # state (retry / enable an online model) instead of crashing.
        raise turn_errors.no_usable_model_error(self.config, e) from e

    async def _on_endpoint_error(self, e: APIError):
        # A 500 whose body says the TOOL CALL would not parse is not an
        # endpoint failure: the server generated fine and then choked on what
        # the model produced. llama.cpp reports it as
        #   500 Failed to parse tool call arguments as JSON: ...
        #       invalid string: missing closing quote
        # which is what a run into the output-token cap looks like — the
        # arguments are cut off mid-string. Observed on Ornith-1.5-9B, which
        # fell into a repetition loop inside a write_file argument and
        # generated to exactly max_output_tokens (8192).
        #
        # Treating that as "endpoint down" put the model on cooldown and,
        # with failover off, aborted the run with NoUsableModelError — a
        # message that sends whoever reads it looking at the server, which is
        # the one thing that was working. Tell the model what went wrong
        # instead and let it try a smaller call.
        if _is_tool_call_parse_error(e) and self.st.toolparse_retry_count < 2:
            self.st.toolparse_retry_count += 1
            logger.warning("unparseable tool call from model (attempt %d) — "
                           "asking for a shorter one", self.st.toolparse_retry_count)
            self._phase("tool_parse_retry", f"{self.st.toolparse_retry_count}/2")
            self.messages = self.messages + [{
                "role": "user",
                "content": (
                    "Your last tool call could not be executed: its JSON arguments "
                    "were cut off before the closing quote, which happens when the "
                    "response runs into the output-token limit. Send the call again "
                    "with a shorter argument — if you are writing a file, write it in "
                    "several smaller calls rather than one long one, and do not repeat "
                    "the same line many times."
                ),
                "_injected_kind": "tool retry",
            }]
            return _AGAIN
        # Same failure seen through a gateway that hides the parser's message.
        # Repeating the request unchanged mostly gives the same broken call
        # (observed on Ornith-1.0-35B: a doubled </parameter>, or a second
        # write_file without its content), so say what to do differently.
        if _is_tool_call_rejected_by_gateway(e) and self.st.toolparse_retry_count < 2:
            self.st.toolparse_retry_count += 1
            logger.warning("tool call rejected by the server (attempt %d): %s — "
                           "asking for a well-formed one", self.st.toolparse_retry_count, e)
            self._phase("tool_parse_retry", f"{self.st.toolparse_retry_count}/2")
            self.messages = self.messages + [{
                "role": "user",
                "content": (
                    "The server could not parse your last tool call, so nothing was "
                    "executed. Send it again as exactly one tool call: include every "
                    "required parameter, and open and close each parameter once. Make "
                    "any further calls in later turns."
                ),
                "_injected_kind": "tool retry",
            }]
            return _AGAIN
        # A dropped socket or a request timeout is not evidence the endpoint
        # is down. The server may have been mid-generation when the client
        # gave up (router reload, closed keep-alive, a LAN switch) — observed
        # with a model streaming 91 t/s and 2193 tokens in 24s, where the
        # only thing that failed was the connection. Retry the same request
        # first: that is the job the SDK's own retries used to do, and they
        # are disabled here (llm_client sets max_retries=0 on the assumption
        # run_turn covers it — for 429 it did, for transport errors it did
        # not).
        if isinstance(e, (APIConnectionError, APITimeoutError)):
            max_transport = max(0, int(getattr(self.config.llm, "transport_retries", 1)))
            if self.st.transport_retry_count < max_transport:
                self.st.transport_retry_count += 1
                logger.warning("transport error on %s (%s) — retrying the same endpoint %d/%d",
                               self.config.llm.base_url, e, self.st.transport_retry_count, max_transport)
                self._phase("transport_retry", f"{self.st.transport_retry_count}/{max_transport}")
                await asyncio.sleep(min(2.0, 0.5 * self.st.transport_retry_count))
                return _AGAIN
        # Plain APIError covers server errors delivered inside a 200 SSE
        # stream body (openai raises the base class there, not
        # InternalServerError) plus any remaining status errors not
        # handled by the clauses above.
        turn_errors.record_model_outcome(self.config, "failure")
        # Failure cooldown: keep the tier ladder off this endpoint until a
        # fresh availability probe confirms it works again (retry-to-revive).
        turn_errors.mark_endpoint_cooldown(self.config)
        # Endpoint unreachable / timed out / 5xx. If failover is on, degrade
        # a remote endpoint to a local model — or, when already local (e.g.
        # a router whose preset fails to load), switch to another live local
        # entry — and retry so the turn survives. Otherwise surface the error.
        fcfg = getattr(self.config, "failover", None)
        new_client = None
        if (fcfg is not None and fcfg.enabled
                and self.st.failover_count < max(1, int(fcfg.max_retries))):
            new_client = turn_errors.try_failover(self.config)
        if new_client is not None:
            self.client = new_client
            self.st.failover_count += 1
            self._phase("failover", f"endpoint error → {self.config.llm.model}")
            logger.warning("failover: endpoint error (%s) — retrying on '%s'", e, self.config.llm.model)
            return _AGAIN
        # Nothing took over — no candidate, failover off, or budget spent.
        # The cooldown set above then buys nothing and costs the turn: this
        # IS the only endpoint left. Drop it and give the original one more
        # chance, once, before surfacing the recoverable no-model state.
        turn_errors.clear_endpoint_cooldown(self.config)
        if self.st.self_retry_count < 1:
            self.st.self_retry_count += 1
            logger.warning("no failover target for %s (%s) — cleared its cooldown, retrying the only "
                           "endpoint once", self.config.llm.base_url, e)
            self._phase("self_retry", "no alternative — retrying the only endpoint")
            await asyncio.sleep(1.0)
            return _AGAIN
        raise turn_errors.no_usable_model_error(self.config, e) from e

    # ── Helpers ─────────────────────────────────────────────────────────────

    def _phase(self, label: str, detail: str = "") -> None:
        if self.cb.on_phase is None:
            return
        try:
            self.cb.on_phase(label, detail)
        except Exception:
            logger.exception("on_phase callback failed")

    def _injected(self, kind: str, text: str, **extra) -> dict:
        """A message the turn writes into history on its own, announced.

        Verify failures, goal checks and nudges are stored as user messages, so
        a resumed session shows them — but the live view never did, and a turn
        that ended on a failing verify looked finished until it was reloaded.

        *kind* travels with the message so neither view has to guess where it
        came from: unlabelled, these read as something the user typed, which is
        exactly what they are not.
        """
        if self.cb.on_injected_message is not None:
            try:
                self.cb.on_injected_message(kind, text)
            except Exception:
                logger.exception("on_injected_message callback failed")
        return {"role": "user", "content": markers.mark(text), "_injected_kind": kind,
                "_source": "harness", **extra}

    def _notify_ctx(self, n: int) -> None:
        if self.cb.on_context_size is None:
            return
        try:
            self.cb.on_context_size(n)
        except Exception:
            logger.exception("on_context_size callback failed")

    def _model_identity(self) -> dict:
        """Entry name / model / tier for the endpoint serving this turn.

        Without these, answering "which model ran turn N" needs a
        time-correlation against the global metrics DB — impossible once
        it rotates. Read at log time so a mid-turn escalation shows up.
        """
        try:
            from agent.config.registry import entry_tier
            from agent.metrics.model_stats import resolve_entry_name
            name = resolve_entry_name(self.config)
            entry = (getattr(self.config, "model_entries", {}) or {}).get(name)
            return {
                "entry_name": name,
                "model": getattr(entry, "model", "") or getattr(self.config.llm, "model", ""),
                "tier": entry_tier(entry) if entry is not None else "local",
                "role": "main",
            }
        except Exception:
            return {"role": "main"}

    def _on_usage_logged(self, u: dict) -> None:
        try:
            gen = u.get("gen_seconds") or 0.0
            out_tok = u.get("output_tokens", 0) or 0
            ttft = u.get("ttft")
            self.side_log.append("llm_calls.jsonl", {
                "turn": self.turn_index,
                **self._model_identity(),
                "input_tokens": u.get("input_tokens", 0) or 0,
                "output_tokens": out_tok,
                "ttft": round(ttft, 3) if ttft else None,
                "gen_seconds": round(gen, 3) if gen else None,
                "stream_seconds": round(u.get("stream_seconds") or 0.0, 3),
                "out_tps": round(out_tok / gen, 1) if gen > 0 else None,
            })
        except Exception as e:
            logger.warning("side_log append failed (llm_call): %s", e)
        if self.cb.on_usage is not None:
            self.cb.on_usage(u)

    def _text_call_nudge(self, content: str, history: list[dict]) -> str:
        """Nudge text for a tool call the model wrote as prose.

        A weak one-liner is ignored by small models: the observed failure was a
        model apologising, then writing the same fabricated tag again for five
        turns. So the repeat gets the schema of the tool it was reaching for
        and a one-call instruction, which is what it lacked — the tag form it
        copied from history carries `…`-truncated arguments, never a schema.
        """
        base = (
            "You wrote a tool call as plain text (a tag, or a '[tool] name(...) → result' line), "
            "including a made-up result. "
            "It was NOT executed — no tool ran and any result you stated is fabricated. "
            "Never write tool calls as text or invent results; call the tool properly now."
        )
        repeats = sum(1 for m in history if m.get("_injected_kind") == _TEXT_CALL_KIND)
        if repeats < 1:
            return base
        names = _unexecuted_tool_names(content)
        schema = self._schema_hint(names)
        extra = (
            f"\n\nThis is violation #{repeats + 1} in this session. "
            "Lines like '[tool] name(...) → result' in the history are RECORDS of calls that "
            "already ran — never a format to write in. Emit ONE real tool call now, "
            "nothing else, no prose."
        )
        if schema:
            extra += f"\n\nSchema of the tool you tried to write:\n{schema}"
        return base + extra

    def _schema_hint(self, names: list[str], limit: int = 900) -> str:
        """JSON parameter schema for the first named tool that actually exists."""
        for name in names:
            for t in self.tools or []:
                fn = t.get("function", {}) if isinstance(t, dict) else {}
                if fn.get("name") != name:
                    continue
                try:
                    params = json.dumps(fn.get("parameters") or {}, ensure_ascii=False)
                except Exception:
                    return ""
                return f"{name}: {params[:limit]}"
        return ""

    def _watch_ctx(self):
        from agent.core.token_watch_calib import Context
        # No session (one-shot runs, tests): a per-process id keeps unrelated
        # runs from pooling into one pending bucket.
        return Context(session=self.session_id or f"proc-{os.getpid()}", turn=self.turn_index)

    def _loop_guard_escalation_note(self) -> dict:
        return self._injected("loop guard", (
            f"[loop guard: switching to a stronger model ({self.config.llm.model}) — the previous "
            f"model was stuck repeating tool calls. Take a different approach.]"
        ))

    def _try_escalate_loop_guard(self, reset, inject_note: bool = True) -> bool:
        """Before a loop-guard hard stop, try swapping to the strong model instead.

        *reset* is a no-arg callback clearing the tripped detector state so the
        strong model isn't instantly re-tripped on the same repeated calls. On
        success: swaps ``client``, flags one-shot escalation, resets the detector,
        injects a user note (unless *inject_note* is False — used when tool result
        messages must land first to keep assistant tool_calls paired), and returns
        True. Returns False (escalation disabled/unavailable/already used) to stop
        exactly as before.
        """
        if not (self.config.auto_tier.enabled and self.config.auto_tier.escalate_on_loop_guard
                and not self.st.tier_escalated):
            return False
        try:
            from agent.core.model_tier import escalate_mid_turn
            _new_client = escalate_mid_turn(self.config, reason="loop_guard")
        except Exception as _e:
            logger.warning("auto-tier loop-guard escalation failed: %s", _e)
            return False
        if _new_client is None:
            return False
        self.client = _new_client
        self.st.tier_escalated = True
        self._phase("tier_escalate", f"loop-guard -> {self.config.llm.model}")
        logger.warning("auto-tier: escalated to strong model '%s' mid-turn (loop guard)", self.config.llm.model)
        try:
            reset()
        except Exception:
            logger.debug("loop-guard detector reset failed (ignored)", exc_info=True)
        if inject_note:
            self.messages = self.messages + [self._loop_guard_escalation_note()]
        return True

    def _delivered(self, i: int):
        """What the model actually received for tool call *i*: the result plus
        whatever the harness appended (error hints, guard notes, compaction), or
        None when nothing was added. The UI shows it for a failed call, so a
        refused edit no longer looks like a silent dead end."""
        if i < len(self.st.delivered_results) and self.st.delivered_results[i] != self.st.raw_results[i]:
            return self.st.delivered_results[i]
        return None

    async def _answer_check(self, answer: str):
        """Classify the reply about to be returned (classify.answer_check).

        → turn_health.Decision or None when disabled / classifier unavailable.
        Metadata + a 300-char excerpt only; never the whole answer.
        """
        from agent.classify import turn_health as _th
        if not _th.answer_enabled(self.config):
            return None
        names = [t.get("function", {}).get("name", "") for t in (self.tools or [])
                 if isinstance(t, dict)]
        state = _th.build_answer_state(self.messages, answer, [n for n in names if n])
        v = await _th.check_answer(self.config, state)
        d = _th.decide_answer(self.config, v, self.st.answer_retried)
        _th.log(self.config, state, v, d.action, "final_answer")
        if v is not None and v.label != "answers_request":
            self._phase("answer_check", f"{v.label} p={v.p:.2f} -> {d.action}")
        return d

    async def _turn_health(self, trigger: str):
        """Ask the classifier whether this turn is still healthy (classify.turn_health).

        → turn_health.Decision, or None when disabled / already asked for this
        trigger / classifier unavailable. Metadata only — see classify/turn_health.py.
        """
        from agent.classify import turn_health as _th
        if (not _th.enabled(self.config) or trigger in self.st.health_probes_done
                or len(self.st.health_probes_done) >= _th.MAX_PROBES_PER_TURN):
            return None
        self.st.health_probes_done.add(trigger)
        counters = {
            "text_call_violations_turn": self.st.nudge_count,
            "text_call_violations_session": sum(
                1 for m in self.messages if m.get("_injected_kind") == _TEXT_CALL_KIND),
            "max_same_file_reads": max(self.st.read_path_counts.values(), default=0),
            "iteration": self.st.iter_count,
        }
        state = _th.build_state(self.messages, counters)
        v = await _th.assess(self.config, state)
        can_escalate = bool(self.config.auto_tier.enabled and self.config.auto_tier.escalate_on_loop_guard
                            and not self.st.tier_escalated)
        d = _th.decide(self.config, v, can_escalate)
        _th.log(self.config, state, v, d.action, trigger)
        if v is not None and d.action != "continue":
            self._phase("turn_health", f"{v.label} p={v.p:.2f} -> {d.action}")
        return d

    def _checkpoint_partial(self) -> None:
        """Publish the round so far for a caller that may never get a return.

        A turn only hands its history back when it finishes. A stop button or a
        dead endpoint therefore threw away tool calls the user had just watched
        run — including the edits they made. Copied at the two points where an
        interruption is likely (waiting on the model, waiting on a tool), which
        is enough for the caller to keep the work rather than the intention.
        """
        if self.partial_sink is not None:
            self.partial_sink[:] = self.messages

    def _late_input(self) -> bool:
        """Text the user sent while the final answer was being written. The
        queue is read at the top of the loop, so the turn goes round once more."""
        return self.inject_queue is not None and not self.inject_queue.empty()
