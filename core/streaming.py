from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import openai

from . import prompt_cache, token_stats, token_watch
from .prompts import apply_prompt_hints, _log_llm_request, _build_call_kwargs
from .tool_calls import _FakeToolCall, _args_span, _parse_text_tool_calls, _parse_qwen_function_xml, _parse_agent_exec_xml
from .tool_discovery import CORE_TOOLS as _CORE_TOOLS

if TYPE_CHECKING:
    from agent.config import Config

logger = logging.getLogger(__name__)


class StreamStalledError(Exception):
    """Raised when an LLM stream produces no chunk within the stall window.

    Signals a wedged backend (e.g. a GPU/HSA lost-wakeup on the llama.cpp side)
    so the turn loop can abort the request — closing the connection frees the
    server slot — and retry instead of hanging forever."""


@dataclass
class StreamedMessage:
    """OpenAI-message-shaped wrapper around a streamed response."""
    content: str | None
    tool_calls: list | None
    reasoning_content: str = ""


@dataclass
class StreamedChoice:
    """OpenAI-choice-shaped wrapper so streaming and non-streaming paths converge."""
    message: StreamedMessage
    finish_reason: str | None


def build_streamed_choice(finish_reason, full_content, raw_tool_calls, reasoning) -> StreamedChoice:
    return StreamedChoice(
        message=StreamedMessage(
            content=full_content,
            tool_calls=raw_tool_calls or None,
            reasoning_content=reasoning or "",
        ),
        finish_reason=finish_reason,
    )

# finish_reason reported when the repetition guard cut the reasoning stream.
REASONING_CUT = "reasoning_repetition"

# Repetition guard: break stream if last N content/reasoning chunks are identical
_REPEAT_WINDOW = 10
_REPEAT_THRESHOLD = 6
# Degenerate single-char runs (e.g. a URL followed by thousands of '0's) have no
# whitespace, so the word-based repetition guard never fires; 120 stays above
# legitimate horizontal rules / separator lines.
_CHAR_RUN_LIMIT = 120
# A run of a short or letterless token (`10`, `]`, `+`, `0,`) is ordinary in
# reasoning about code and data: `mul 10 10 10 10 10 10`, `[1 [2 [3]]] ] ] ]`, an
# RPN string `2 2 2 2 2 2 + + + + +`. At the word threshold of 6 these cut the
# reasoning of models working in a prefix-notation language (models-test
# novel-lang-xl, 2026-12-06: 9 of 16 sessions ended on such a cut). Such tokens
# need a much longer run to count as a loop.
_SHORT_TOKEN_THRESHOLD = 40

_NARRATION_PHRASES = [
    "i'll apply", "i will apply", "let me apply",
    "i'll patch", "i will patch", "let me patch",
    "i'll write", "i will write", "let me write",
    "i'll modify", "i will modify", "let me modify",
    "i'll update", "i will update", "let me update",
    "i'll change", "i will change", "let me change",
    "i'll create", "i will create", "let me create",
    "i need to write", "i need to create", "i need to modify", "i need to patch",
    "i should write", "i should create", "i should modify", "i should patch",
    "using patch_file", "using write_file",
]

# One source for both narration patterns below. Two hand-maintained copies of
# this list had drifted: `explore`, `find_symbol`, `find_tools` and `grep_code`
# are in CORE_TOOLS and were in neither, so a fabricated <grep_code> reached the
# user as a real search result with no nudge. CORE_TOOLS is imported so adding a
# core tool covers it automatically; _EXTRA_NARRATABLE holds the on-demand tools
# that are not core. `tool_discovery` imports nothing but __future__, so this is
# import-safe.
_EXTRA_NARRATABLE: frozenset[str] = frozenset({
    "patch_file", "search_archive", "web_fetch", "web_search",
    "git_blame", "git_related_files",
    "replace_symbol", "undo_file",
})

#: Every tool name a model might narrate instead of calling. Longest-first so the
#: alternation cannot match a prefix of a longer name (e.g. `git_log` before
#: `git_logs` would truncate; ordering removes the class of bug entirely).
_NARRATABLE_NAMES: tuple[str, ...] = tuple(
    sorted(_CORE_TOOLS | _EXTRA_NARRATABLE, key=lambda n: (-len(n), n))
)
_NARRATABLE_ALT = "|".join(_NARRATABLE_NAMES)

# Models that output bare Python-style function calls as text instead of invoking the tool API.
# Matched against the stripped start of the response (first non-whitespace line).
_BARE_TOOL_CALL_RE = re.compile(
    r"^(" + _NARRATABLE_ALT + r")\s*\(",
    re.MULTILINE,
)

# Tool names written as XML tags in prose, e.g.
#   <web_search query="...">...fabricated results...</web_search>
#   <write_file path="..." content="...">
# The parser never produced a call from these (it knows <agent_exec>,
# <function=name> and JSON forms), so the tag — and any result the model wrote
# inside it — is pure narration. Seen on heavily quantised Qwen3.5 (IQ2_S).
_PSEUDO_TOOL_TAG_RE = re.compile(
    r"<(" + _NARRATABLE_ALT + r")(?=[\s>])"
)



# ── prose vs code, shared by every narration check ──────────────────────────
# All three checks below used `text.split("```")` and looked at even segments.
# That knows exactly one code syntax, so four things read as prose and produced
# spurious nudges: inline `backticks`, ~~~ fences, indented blocks, and the model
# quoting a tag while explaining it. The last one matters most, because the nudge
# text itself names <agent_exec> and <tool_name ...>: once such a line is in
# history the detector can feed itself. The deadloop corpus has
# `<agent_exec tool="grep_code" ...>` repeated 138 times in one message.
_CODE_REGION_RE = re.compile(
    r"```.*?(?:```|\Z)"      # fenced block; tolerate an unterminated one
    r"|~~~.*?(?:~~~|\Z)"
    r"|`[^`\n]*`",            # inline code, single line only
    re.DOTALL,
)
_INDENTED_LINE_RE = re.compile(r"^(?:[ ]{4,}|\t)", re.MULTILINE)


def _split_prose_code(text: str) -> list[tuple[bool, str]]:
    """Alternating (is_prose, segment). Concatenating the segments rebuilds
    `text` exactly, so a caller may rewrite prose and leave code verbatim."""
    out: list[tuple[bool, str]] = []
    pos = 0
    for m in _CODE_REGION_RE.finditer(text):
        if m.start() > pos:
            out.extend(_split_indented(text[pos:m.start()]))
        out.append((False, m.group(0)))
        pos = m.end()
    if pos < len(text):
        out.extend(_split_indented(text[pos:]))
    return out


def _split_indented(chunk: str) -> list[tuple[bool, str]]:
    """Indented lines are code; keep line endings with their line."""
    out: list[tuple[bool, str]] = []
    for line in chunk.splitlines(keepends=True):
        is_code = bool(_INDENTED_LINE_RE.match(line))
        if out and out[-1][0] == (not is_code):
            out[-1] = (not is_code, out[-1][1] + line)
        else:
            out.append((not is_code, line))
    return out


def _prose_only(text: str) -> str:
    return "".join(s for is_prose, s in _split_prose_code(text) if is_prose)


# A quotation is not a call. A narrated call carries an attribute (`name="v"`) or
# closes immediately; `<grep_code ...>` with a literal ellipsis is someone talking
# *about* the tag, which is exactly what the nudge text does.
_PSEUDO_TOOL_CALL_RE = re.compile(
    r"<(" + _NARRATABLE_ALT + r")(?:\s*>|\s+(?!\.\.\.)[a-zA-Z_][\w.-]*\s*=)"
)

def _has_pseudo_tool_tag(text: str) -> bool:
    """True if a tool name is written as a tag in prose, outside any code."""
    return bool(_PSEUDO_TOOL_CALL_RE.search(_prose_only(text)))


# History compaction renders an executed round as one line per call:
#   [tool] edit_file(path='x.js', purpose='…') → ok
# (history_ops._tool_summary_line). Models imitate whatever history shows, so
# the same line arriving in a *fresh* response is a fabricated call, not a
# record of one — no parser turns it into a call, and its stated result is
# invented. Detected here so it is nudged and marked like an <agent_exec> tag.
_TOOL_SUMMARY_RE = re.compile(r"^[ \t]*\[tool\]\s+(\w+)\s*\(", re.MULTILINE)


def _has_fake_tool_summary(text: str) -> bool:
    """True if a compaction-summary line appears in prose, outside any code."""
    return bool(_TOOL_SUMMARY_RE.search(_prose_only(text)))


def _has_harness_marker(text: str) -> bool:
    """True if the model reproduced the harness source marker (core/markers.py).

    One rule for the whole family of harness notes: the marker is written by us
    and neutralised in everything that comes back from a tool, so a model
    message carrying it is an imitation, whatever shape it copied."""
    from agent.core import markers
    return markers.contains(_prose_only(text))


def _unexecuted_tool_names(text: str) -> list[str]:
    """Tool names the model wrote as text instead of calling, in order seen.

    Feeds the escalated nudge, which quotes the schema of the tool the model
    was reaching for instead of repeating a generic "call it properly".
    """
    prose = _prose_only(text)
    names: list[str] = []
    for m in re.finditer(
        r'<agent_exec\s+tool="(\w+)"'
        r'|' + _TOOL_SUMMARY_RE.pattern
        + r'|<(' + _NARRATABLE_ALT + r')(?:\s*>|\s+(?!\.\.\.)[a-zA-Z_][\w.-]*\s*=)'
        r'|^(' + _NARRATABLE_ALT + r')\s*\(',
        prose, re.MULTILINE,
    ):
        name = next((g for g in m.groups() if g), None)
        if name and name not in names:
            names.append(name)
    return names


# Role labels that leak as residue right after a control token (e.g. "<|im_start|>thought",
# "<|im_start|>assistantHello"). Only stripped when adjacent to a control token — a bare
# occurrence is real text ("userId", "ask the user").
_ROLE_ALT = r"thought|user|assistant|system|tool"
# Control tokens leaked into content: <|im_start|>, <|imend>, <channel|>, Gemma's <|"|>,
# DeepSeek's fullwidth <｜tool▁calls▁begin｜>. The pipe must touch the bracket and the name
# must be one word: "<a || b>", "x < 1 | y > 2" and "Map<A|B>" are code.
_CTRL_NAME = r'(?:[\w▁./:-]{1,64}|")'
_CTRL_TOKEN_RE = re.compile(
    r"(?:<[|｜]" + _CTRL_NAME + r"[|｜]?>|<" + _CTRL_NAME + r"[|｜]>)"
    r"(?:\s*(?i:" + _ROLE_ALT + r")(?:\b|(?=[A-Z])))?"
)
_TRAILING_CTRL_RE = re.compile(r"(?:\s*" + _CTRL_TOKEN_RE.pattern + r")+\s*\Z")
# A leaked thinking label with its token already gone: "thoughtLet me fix this", or alone.
_LEADING_THOUGHT_RE = re.compile(r"\A\s*thought(?:(?=[A-Z])|\s*\Z)")


# A deadloop repeats a whole LINE, not a token, so the token-run check below is
# blind to it. Measured against the real loops in the agent logs: "I'll read from
# 370 to 550." x177 -> False, `self.last_request_time = time.time()` x64 -> False.
# Both are caught by counting repeated lines in a bounded tail instead.
#
# Bounds matter: this runs on the whole accumulated content for every streamed
# token, so it is already O(n^2) in the response. The line scan therefore looks at
# a fixed tail and a fixed number of lines, adding a constant, not another factor.
_LINE_TAIL_CHARS = 4000      # how far back to look
_LINE_WINDOW = 40            # qualifying lines considered
_LINE_REPEAT_THRESHOLD = 6   # identical lines in that window to call it a loop
_LINE_MIN_LEN = 20           # shorter lines legitimately repeat in code: }, pass, return


def _line_repetition_guard(content: str) -> bool:
    """True when one substantial line dominates the tail — the deadloop shape.

    Counts rather than requiring adjacency: real loops interleave. The log case
    alternated "I'll read from 370 to 550." with "Wait, I'll also check ...", which
    a run-length check would miss. The length floor keeps `}`, `pass` and `return
    None` from tripping it, since those repeat legitimately in generated code.
    """
    lines = [ln.strip() for ln in content[-_LINE_TAIL_CHARS:].splitlines()]
    lines = [ln for ln in lines if len(ln) >= _LINE_MIN_LEN][-_LINE_WINDOW:]
    if len(lines) < _LINE_REPEAT_THRESHOLD:
        return False
    from collections import Counter
    return Counter(lines).most_common(1)[0][1] >= _LINE_REPEAT_THRESHOLD


def _repetition_guard(content: str, threshold: int = _REPEAT_THRESHOLD) -> bool:
    """Check if last third of text repeats same word/phrase (model stuck in loop).

    Splits tail into word tokens, counts runs of identical tokens.
    Returns True when same token appears >threshold times consecutively.
    """
    tail = content[-_CHAR_RUN_LIMIT:]
    if len(tail) >= _CHAR_RUN_LIMIT and len(set(tail)) == 1:
        return True
    if _line_repetition_guard(content):
        return True
    words = content.split()
    if len(words) < threshold:
        return False
    # Runs of the same token; short or letterless tokens need a longer run.
    run_count = 1
    for i in range(len(words) - 1, 0, -1):
        if words[i] == words[i - 1]:
            run_count += 1
            if run_count >= _token_run_threshold(words[i], threshold):
                return True
        else:
            run_count = 1
    return False


def _token_run_threshold(word: str, threshold: int) -> int:
    if len(word) <= 2 or not any(c.isalpha() for c in word):
        return max(threshold, _SHORT_TOKEN_THRESHOLD)
    return threshold


def _strip_text_tool_calls(text: str) -> str:
    """Strip call:function_name{...} fragments, keeping surrounding text.

    Finds the end of a call with the same _args_span as _parse_text_tool_calls.
    """
    parts = []
    last_end = 0
    call_re = re.compile(r"call:\w+\s*\{")
    while (m := call_re.search(text, last_end)) is not None:
        parts.append(text[last_end:m.start()])
        last_end = _args_span(text, m.end() - 1)[0]
    parts.append(text[last_end:])
    return "".join(parts).strip()


def _strip_qwen_function_xml(text: str) -> str:
    """Strip <function=name>...</function> blocks, keeping surrounding text."""
    return re.sub(r"<function=\w+>.*?</function>", "", text, flags=re.DOTALL).strip()


def _strip_agent_exec_xml(text: str) -> str:
    """Strip <agent_exec .../> and <agent_exec ...>...</agent_exec> blocks.

    Also handles malformed tags where args attribute is unclosed (no terminating ">)
    and tags whose attribute values contain > (e.g. Python -> syntax).
    """
    # Attribute content: handles quoted values that may contain >
    _AV = r'(?:"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'|[^>\'"])*'
    text = re.sub(r'<agent_exec\s+' + _AV + r'\s*/>', "", text, flags=re.DOTALL)
    text = re.sub(r'<agent_exec\s+' + _AV + r'\s*>.*?</agent_exec>', "", text, flags=re.DOTALL)
    # Malformed: args=" is never closed — strip from tag start to end of string
    text = re.sub(r'<agent_exec\s+tool="\w+"\s+args="(?:[^"\\]|\\.)*$', "", text, flags=re.DOTALL)
    return text.strip()


# No literal "<agent_exec" and no "[tool] name(" in the note — the marking
# regexes would re-match it.
_UNEXECUTED_EXEC_NOTE = "[removed: tool call written as text — this tool was NOT executed]"


_HARNESS_NOTE_LINE_RE = re.compile(
    r"^[ \t]*\[(?:loop guard:|released \w+ |goal check\]|confidence guard)[^\n]*$", re.MULTILINE)


def _mark_unexecuted_agent_exec(text: str) -> str:
    """Replace leftover <agent_exec> tags with an explicit not-executed marker.

    Tags still present at the end of a turn were rejected by the parser
    (unparseable tool name like "run_argv (extracted)", malformed args) and so
    never executed. Leaving them verbatim shows the model's fabricated result
    to the user as if real, and re-seeds the format for future imitation.
    """
    return _mark_unexecuted_tool_tags(text)


def _mark_unexecuted_tool_tags(text: str) -> str:
    """Mark every unexecuted tool tag: <agent_exec> and bare tool-name tags
    (<write_file ...>, <web_search ...>) alike. Neither form ever ran, so any
    result written inside one is fabricated."""
    _AV = r'(?:"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'|[^>\'"])*'
    note = _UNEXECUTED_EXEC_NOTE

    def _sub(seg: str, tag: str) -> str:
        seg = re.sub(r'<' + tag + r'\b' + _AV + r'\s*/>', note, seg, flags=re.DOTALL)
        seg = re.sub(r'<' + tag + r'\b' + _AV + r'\s*>.*?</' + tag + r'>', note, seg, flags=re.DOTALL)
        # Malformed tail: tag opened but never closed before end of segment
        seg = re.sub(r'<' + tag + r'\b' + _AV + r'\s*>?(?:(?!</' + tag + r'>).)*$', note, seg, flags=re.DOTALL)
        return seg

    # Code stays verbatim — a tag quoted there is content, not a call.
    out = []
    for is_prose, seg in _split_prose_code(text):
        if is_prose:
            if "<agent_exec" in seg:
                seg = _sub(seg, "agent_exec")
            for m in set(_PSEUDO_TOOL_CALL_RE.findall(seg)):
                seg = _sub(seg, m)
            # Fabricated compaction-summary lines: the whole line goes, so the
            # invented result never reads as a real one.
            seg = re.sub(r"^[ \t]*\[tool\]\s+\w+\s*\(.*$", note, seg, flags=re.MULTILINE)
            # Harness notes the model copied into its own prose ("[loop guard:
            # …]", "[released read_file …]"): authored by us, never by the
            # model — kept, they read as its own findings and get re-copied.
            seg = _HARNESS_NOTE_LINE_RE.sub("", seg)
            # Any line carrying the source marker: ours by definition, so the
            # model only has it by copying (core/markers.py).
            from agent.core import markers as _markers
            seg = _markers.drop_marked_lines(seg, note)
        out.append(seg)
    text = "".join(out)
    # One marker per run of fabricated lines is enough to say what happened.
    text = re.sub(r"(" + re.escape(note) + r")(?:\s*" + re.escape(note) + r")+", r"\1", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _strip_think_blocks(text: str) -> str:
    """Drop <think>...</think>, except where the opening tag is quoted in code."""
    pos = 0
    while (start := text.find("<think>", pos)) != -1:
        code = next((m for m in _CODE_REGION_RE.finditer(text) if m.start() <= start < m.end()), None)
        if code is not None:
            pos = code.end()
            continue
        end = text.find("</think>", start)
        if end == -1:
            break
        text = text[:start] + text[end + len("</think>"):]
        pos = start
    return text


def _clean_output(text: str) -> str:
    """Strip leaked control tokens and thinking artifacts from model output.

    Code regions are left alone: a token quoted there is content. The exception is
    a run of tokens at the very end, which can follow an unterminated fence.
    """
    text = _strip_think_blocks(text)
    text = _TRAILING_CTRL_RE.sub("", text)
    text = "".join(_CTRL_TOKEN_RE.sub("", seg) if is_prose else seg
                   for is_prose, seg in _split_prose_code(text))
    return _LEADING_THOUGHT_RE.sub("", text).strip()


def _clean_part(raw: str, *, keep_head: bool, keep_tail: bool) -> str:
    """_clean_output for one part of a reply that is joined from several calls.

    The whitespace at a cut belongs to the text: without it "x = 1\n" + "y = 2"
    is joined into one line.
    """
    text = _clean_output(raw)
    if not text:
        return text
    head = raw[:len(raw) - len(raw.lstrip())] if keep_head else ""
    tail = raw[len(raw.rstrip()):] if keep_tail else ""
    return head + text + tail


def _has_unexecuted_agent_exec(text: str) -> bool:
    """True if an <agent_exec> tag appears outside ``` code fences.

    A tag surviving to this point was rejected by the parser (unparseable tool
    name, malformed args) and never executed. Fenced occurrences are excluded:
    quoting the tag in a code block (e.g. when working on this codebase) is
    legitimate content, not a hallucinated call.
    """
    return "<agent_exec" in _prose_only(text)


def _is_narrating_tool_use(text: str) -> bool:
    # A leftover <agent_exec> tag means the parser rejected it (bad tool name /
    # malformed args) — the model wrote a tool call as text, often with a
    # fabricated result. Treat as narration so the turn loop re-prompts.
    if _has_unexecuted_agent_exec(text):
        return True
    # Same failure, different syntax: <write_file ...>, <web_search ...> etc.
    if _has_pseudo_tool_tag(text):
        return True
    # Same failure again: a fabricated "[tool] name(...) → result" summary line.
    if _has_fake_tool_summary(text):
        return True
    lower = text.lower()
    if any(phrase in lower for phrase in _NARRATION_PHRASES):
        return True
    # Bare function-call syntax: model outputs `write_file(...)` as text instead of API call.
    # Seen on Qwen2.5-14B-Instruct-1M K_M quants — correct task understanding, wrong output format.
    return bool(_BARE_TOOL_CALL_RE.search(text))


def _strip_tool_blocks(text: str) -> str:
    from .tool_calls import _TAG_RE
    text = _TAG_RE.sub("", text)
    return text.strip()


def _gpu_slot(config):
    """Context manager: acquire GPU semaphore only when the model is GPU-bound."""
    from agent.core.model_status import gpu_slot as _gs
    if config.llm.gpu:
        return _gs()
    from contextlib import asynccontextmanager
    @asynccontextmanager
    async def _noop():
        yield
    return _noop()


class _StreamStopped(Exception):
    """Internal: stop_event was set while waiting on a quiet stream."""


async def _safe_close(stream) -> None:
    try:
        await stream.close()
    except Exception:
        pass


async def _next_chunk(stream_it, *, budget_s: int, heartbeat_s: int, waiting_for: str,
                      stop_event=None, on_heartbeat=None, waited: float = 0.0):
    """Await the next stream chunk while keeping the wait observable and interruptible."""
    return await _await_budgeted(
        stream_it.__anext__(), budget_s=budget_s, heartbeat_s=heartbeat_s,
        waiting_for=waiting_for, stop_event=stop_event, on_heartbeat=on_heartbeat,
        waited=waited)


async def _await_budgeted(aw, *, budget_s: int, heartbeat_s: int, waiting_for: str,
                          stop_event=None, on_heartbeat=None, waited: float = 0.0):
    """Await ``aw`` while keeping the wait observable and interruptible.

    Unlike a flat ``wait_for``, this distinguishes a slow-but-alive backend from a
    wedged one: it polls in ``heartbeat_s`` slices, emits a heartbeat on each slice
    (so a long prefill never looks frozen), honours ``stop_event`` mid-wait, and only
    declares a stall (``TimeoutError``) once the whole ``budget_s`` elapses with no chunk.
    ``budget_s``/``heartbeat_s`` of 0 disable the limit / the heartbeat respectively.
    ``waited`` is time already spent on the same fuse, so a budget can span calls.
    """
    pending = asyncio.ensure_future(aw)

    def _abandon() -> None:
        # Cancel and retrieve any late exception, otherwise asyncio logs
        # "exception was never retrieved" for a task that failed after we
        # gave up on it.
        pending.cancel()
        pending.add_done_callback(
            lambda t: t.cancelled() or t.exception())

    while True:
        if budget_s <= 0 and heartbeat_s <= 0:
            return await pending
        slice_s = heartbeat_s if heartbeat_s > 0 else budget_s
        if budget_s > 0:
            slice_s = min(slice_s, max(0.01, budget_s - waited))
        # asyncio.wait (not wait_for+shield): a timeout leaves `pending`
        # untouched, so a chunk or error landing between slices is picked up
        # on the next pass instead of tripping asyncio's "exception in
        # shielded future" handler.
        done, _ = await asyncio.wait({pending}, timeout=slice_s)
        if done:
            return pending.result()
        waited += slice_s
        if stop_event is not None and stop_event.is_set():
            _abandon()
            raise _StreamStopped
        if budget_s > 0 and waited >= budget_s:
            _abandon()
            raise asyncio.TimeoutError
        if on_heartbeat is not None:
            try:
                # The budget travels with the heartbeat so the consumer can say
                # "40s of 260s" instead of a bare elapsed count that means
                # nothing without knowing what this model normally needs.
                on_heartbeat(waiting_for, int(waited), int(budget_s))
            except Exception:
                logger.exception("on_heartbeat callback failed")


async def _stream_response(client, config: "Config", api_messages, tools, on_token, on_usage=None, on_reasoning=None, stop_event=None, on_stall_progress=None, token_stats_out: list | None = None, watch_cut_ok: bool = True, watch_ctx=None, continuing: bool = False):
    from agent._tokens import count_tokens_approx
    from agent.memory.compactor import _count_tokens_approx
    from agent.core.model_status import _inc as _ms_inc, _dec as _ms_dec, provider_label

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_arg_chars = 0
    tc_acc: dict[int, dict] = {}
    finish_reason = "stop"

    api_messages = apply_prompt_hints(api_messages, config)
    _log_llm_request(api_messages, tools, config)
    # Last step before the wire: hint injection rewrites the system message, so
    # breakpoints have to be placed after it or they mark stale content.
    api_messages = prompt_cache.prepare(api_messages, config)
    t_start = time.monotonic()
    t_first_token: float | None = None
    server_usage: dict | None = None

    _base_url = str(getattr(client, "base_url", "") or getattr(config.llm, "base_url", ""))
    _endpoint = provider_label(_base_url)
    _model = getattr(config.llm, "model", None)
    _ms_inc("main", _endpoint, _model)
    _ts_rows: list[list] | None = [] if token_stats.wanted(config, _base_url) else None
    _ts_utf8 = token_stats.utf8_decoder()
    _watch = (token_watch.LiveWatch(config, allow_cut=watch_cut_ok, model=_model, ctx=watch_ctx)
              if _ts_rows is not None and token_watch.enabled(config) else None)
    # Two distinct fuses: prefill (no first token yet) emits no chunks while the
    # backend chews a big prompt — that is slow, not wedged, so it gets a generous
    # TTFT budget. Once tokens flow, a gap means the backend actually stalled, so
    # the tighter inter-chunk budget applies. Conflating them false-trips on long
    # prefills, and the retry then doubles backend load.
    ttft_s = int(getattr(config.llm, "stream_ttft_seconds", 0) or 0)
    stall_s = int(getattr(config.llm, "stream_stall_seconds", 0) or 0)
    heartbeat_s = int(getattr(config.llm, "stream_heartbeat_seconds", 0) or 0)
    # Prefill budget from this model's own measured history, scaled to the
    # prompt actually being sent: the fixed setting has to cover a cold box
    # chewing 200k tokens, which makes it far too loose for a normal turn.
    # Only tightens/loosens the FIRST-token fuse — once tokens flow, a gap
    # is a wedge regardless of how big the prompt was.
    if ttft_s > 0 and getattr(config.llm, "stream_ttft_adaptive", True):
        try:
            from agent.metrics.ttft_expect import expect_for_config
            exp = expect_for_config(config, _count_tokens_approx(api_messages))
            if exp.adaptive:
                logger.debug("ttft budget %.0fs (was %ds) from %d samples",
                             exp.budget_s, ttft_s, exp.samples)
                ttft_s = int(exp.budget_s)
        except Exception:
            logger.debug("adaptive ttft budget unavailable", exc_info=True)
    t_request: float | None = None

    async def _open_stream(**kw):
        # llama-server (and its router proxy) holds the response headers until
        # the first token, so create() itself is the prefill wait. Left outside
        # the TTFT fuse, a request queued behind a wedged slot hangs for the
        # whole client timeout (600s) instead of the TTFT budget.
        nonlocal t_request
        t_request = time.monotonic()
        try:
            return await _await_budgeted(
                client.chat.completions.create(
                    messages=api_messages,
                    tools=tools if tools else None,
                    stream=True,
                    stream_options={"include_usage": True},
                    **kw,
                ),
                budget_s=ttft_s, heartbeat_s=heartbeat_s,
                waiting_for="first token (prefill)",
                stop_event=stop_event, on_heartbeat=on_stall_progress,
            )
        except asyncio.TimeoutError:
            raise StreamStalledError(
                f"LLM stream stalled: no response for {ttft_s}s "
                "(no first token — prefill exceeded budget or backend wedged)"
            ) from None

    try:
        stream = None
        try:
            async with _gpu_slot(config):
                call_kwargs = _build_call_kwargs(config)
                if _ts_rows is not None:
                    ts_kw = token_stats.request_kwargs(config)
                    extra = {**(call_kwargs.get("extra_body") or {}), **ts_kw.pop("extra_body", {})}
                    ts_call = {**call_kwargs, **ts_kw, **({"extra_body": extra} if extra else {})}
                    try:
                        stream = await _open_stream(**ts_call)
                    except openai.BadRequestError as e:
                        # Capture is optional; never let it cost the turn.
                        if not token_stats.is_rejection(e):
                            raise
                        token_stats.mark_unsupported(_base_url, e)
                        _ts_rows = None
                if _ts_rows is None:
                    stream = await _open_stream(**call_kwargs)
        except _StreamStopped:
            logger.info("stream: stop_event set while waiting for response")
            finish_reason = "stop"

        stream_it = stream.__aiter__() if stream is not None else None
        while stream_it is not None:
            # Cooperative interrupt: a hung `async for` never yields back to the
            # turn loop, so check the stop flag on every chunk boundary.
            if stop_event is not None and stop_event.is_set():
                logger.info("stream: stop_event set — closing stream")
                finish_reason = "stop"
                await _safe_close(stream)
                break
            before_first = t_first_token is None
            budget_s = ttft_s if before_first else stall_s
            waiting_for = "first token (prefill)" if before_first else "next token"
            # The TTFT fuse already started ticking inside create().
            waited = (time.monotonic() - t_request) if before_first and t_request else 0.0
            try:
                chunk = await _next_chunk(
                    stream_it,
                    budget_s=budget_s,
                    heartbeat_s=heartbeat_s,
                    waiting_for=waiting_for,
                    stop_event=stop_event,
                    on_heartbeat=on_stall_progress,
                    waited=waited,
                )
            except StopAsyncIteration:
                break
            except _StreamStopped:
                logger.info("stream: stop_event set mid-wait — closing stream")
                finish_reason = "stop"
                await _safe_close(stream)
                break
            except asyncio.TimeoutError:
                await _safe_close(stream)
                why = (
                    "no first token — prefill exceeded budget or backend wedged"
                    if before_first else
                    "stopped emitting mid-stream — backend likely wedged"
                )
                raise StreamStalledError(
                    f"LLM stream stalled: no chunk for {budget_s}s ({why})"
                )
            u = getattr(chunk, "usage", None)
            if u is not None:
                server_usage = {
                    "prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
                    "completion_tokens": getattr(u, "completion_tokens", 0) or 0,
                    "total_tokens": getattr(u, "total_tokens", 0) or 0,
                    # Part of prompt_tokens that the endpoint served from cache.
                    # 0 means "not reported", which is not the same as a miss.
                    "cached_tokens": prompt_cache.extract_cached_tokens(u),
                }

            choice = chunk.choices[0] if chunk.choices else None
            if choice is None:
                continue
            if _ts_rows is not None:
                try:
                    _ts_rows.extend(token_stats.chunk_rows(
                        choice, _ts_rows[-1][5] if _ts_rows else "c", _ts_utf8))
                except Exception:
                    logger.debug("token_stats: chunk parse failed", exc_info=True)
                if _watch is not None and _ts_rows and _watch.feed(_ts_rows):
                    # Derailed/collapsed mid-call: the turn discards this call
                    # and re-runs it (token_watch retry), so stop paying for it.
                    await _safe_close(stream)
                    break

            if choice.finish_reason:
                finish_reason = choice.finish_reason

            delta = choice.delta
            rc = getattr(delta, "reasoning_content", None)
            if rc:
                if t_first_token is None:
                    t_first_token = time.monotonic()
                reasoning_parts.append(rc)
                if on_reasoning is not None:
                    try:
                        on_reasoning(rc)
                    except Exception:
                        logger.exception("on_reasoning callback failed")
                if _repetition_guard("".join(reasoning_parts)):
                    logger.warning("Repeating reasoning content detected — breaking stream "
                                   "(tail: %r)", "".join(reasoning_parts)[-160:])
                    # Tells run_turn the call was cut, not answered: with no
                    # content and no tool call it would otherwise end the turn.
                    finish_reason = REASONING_CUT
                    break
            if delta.content:
                if t_first_token is None:
                    t_first_token = time.monotonic()
                content_parts.append(delta.content)
                on_token(delta.content)
                if _repetition_guard("".join(content_parts)):
                    logger.warning("Repeating content detected — breaking stream")
                    break
            for tc_delta in (delta.tool_calls or []):
                if t_first_token is None:
                    t_first_token = time.monotonic()
                if tc_delta.function and tc_delta.function.arguments:
                    tool_arg_chars += len(tc_delta.function.arguments)
                idx = tc_delta.index
                if idx not in tc_acc:
                    tc_acc[idx] = {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                if tc_delta.id:
                    tc_acc[idx]["id"] = tc_delta.id
                if tc_delta.function:
                    if tc_delta.function.name:
                        tc_acc[idx]["function"]["name"] += tc_delta.function.name
                    if tc_delta.function.arguments:
                        tc_acc[idx]["function"]["arguments"] += tc_delta.function.arguments
    except openai.APIError as e:
        # The server failed after it had begun sending a tool call. run_turn needs
        # to know: some gateways hide an unparsable call behind a generic 5xx.
        if tc_acc:
            e.tool_call_started = True
        raise
    finally:
        _ms_dec("main", _endpoint, _model)

    if _ts_rows:
        record = token_stats.build_record(
            _ts_rows, model=_model, limit=int(getattr(config.token_stats, "max_tokens", 4000)))
        if _watch is not None:
            try:
                if watch_ctx is not None:
                    # Prompt size the server actually saw, for drift-vs-context.
                    watch_ctx.ctx_tokens = ((server_usage or {}).get("prompt_tokens")
                                            or _count_tokens_approx(api_messages))
                # Window scans + calibration file I/O: ~0.1s on a long call —
                # off the event loop so the UI keeps streaming other events.
                record["watch"] = await asyncio.to_thread(
                    token_watch.evaluate, _ts_rows, config, model=_model,
                    truncated=record["truncated"], tripped=_watch.tripped, ctx=watch_ctx,
                    summary=record.get("summary"))
            except Exception:
                logger.warning("token_watch: evaluation failed", exc_info=True)
        if token_stats_out is not None:
            token_stats_out.append(record)
        token_stats.publish(record)

    raw_content = "".join(content_parts)
    full_content = _clean_part(raw_content, keep_head=continuing,
                               keep_tail=finish_reason == "length" and not tc_acc)
    if tc_acc:
        tool_calls = []
        for idx in sorted(tc_acc):
            raw = tc_acc[idx]
            raw_args = raw["function"]["arguments"] or "{}"
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                # Don't silently drop malformed args to {}. Try the flat-arg
                # recovery parser first; if that fails too, preserve the raw
                # string verbatim so execute_tool reports it as invalid JSON
                # and failure_report captures raw_arguments (matches the
                # non-streaming path, which keeps the raw string).
                from .tool_calls import _try_parse_flat_args
                args = _try_parse_flat_args(raw_args)
            fc = _FakeToolCall(raw["function"]["name"], args or {})
            if args is None:
                fc.function.arguments = raw_args
            fc.id = raw["id"] or fc.id
            tool_calls.append(fc)
    elif raw_content:
        # No native function calls — try text-based tool calls from raw content
        text_calls = _parse_text_tool_calls(raw_content)
        if text_calls:
            tool_calls = [_FakeToolCall(c["name"], c["arguments"]) for c in text_calls]
            # From the raw text, where the calls were found: cleaning first
            # removes Gemma's <|"|> quotes and moves the end of a call.
            full_content = _clean_output(_strip_text_tool_calls(raw_content))
        else:
            # Fallback: Qwen3 <function=name>...<parameter>...</parameter> XML
            text_calls = _parse_qwen_function_xml(raw_content)
            if text_calls:
                tool_calls = [_FakeToolCall(c["name"], c["arguments"]) for c in text_calls]
                full_content = _strip_qwen_function_xml(full_content)
            else:
                # Fallback: <agent_exec tool="name" args="key='val', ..."/> format
                text_calls = _parse_agent_exec_xml(raw_content)
                if text_calls:
                    tool_calls = [_FakeToolCall(c["name"], c["arguments"]) for c in text_calls]
                    full_content = _strip_agent_exec_xml(full_content)
                else:
                    tool_calls = None
    else:
        tool_calls = None

    t_end = time.monotonic()
    full_reasoning = "".join(reasoning_parts)
    stream_seconds = max(1e-6, t_end - t_start)
    gen_seconds = max(1e-6, t_end - (t_first_token or t_start))
    if on_usage is not None:
        content_tokens = count_tokens_approx(full_content) if full_content else 0
        reasoning_tokens = count_tokens_approx(full_reasoning) if full_reasoning else 0
        tool_tokens = tool_arg_chars // 4
        output_tokens = (
            server_usage["completion_tokens"]
            if server_usage and server_usage["completion_tokens"]
            else content_tokens + reasoning_tokens + tool_tokens
        )
        input_tokens = (
            server_usage["prompt_tokens"]
            if server_usage and server_usage["prompt_tokens"]
            else _count_tokens_approx(api_messages)
        )
        on_usage({
            "input_tokens": input_tokens,
            "cached_input_tokens": (server_usage or {}).get("cached_tokens", 0),
            "output_tokens": output_tokens,
            "content_tokens": content_tokens,
            "reasoning_tokens": reasoning_tokens,
            "tool_tokens": tool_tokens,
            "stream_seconds": stream_seconds,
            "gen_seconds": gen_seconds,
            "ttft": (t_first_token - t_start) if t_first_token else None,
        })

    n_tool_calls = len(tool_calls) if tool_calls else 0
    logger.debug(
        "_stream_response: finish=%r content=%dch reasoning=%dch tools=%d stream=%.1fs gen=%.1fs",
        finish_reason, len(full_content), len(full_reasoning),
        n_tool_calls, stream_seconds, gen_seconds,
    )
    # The text itself, not just its length: without it a run cannot be read back as
    # "checked the spec" vs "fitted the test to the code" (models-test, 2026-11-26).
    if full_reasoning and logger.isEnabledFor(logging.DEBUG):
        logger.debug("_stream_response: reasoning_text=%s", json.dumps(full_reasoning, ensure_ascii=False))

    return finish_reason, full_content, tool_calls, full_reasoning
