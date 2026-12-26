from __future__ import annotations

import asyncio
import contextvars
import inspect
import json
import logging
import re
import traceback
import uuid
from typing import TYPE_CHECKING

from agent.tools.files.paths import PathAccessDenied

if TYPE_CHECKING:
    from agent.config import Config

logger = logging.getLogger(__name__)

_TOOL_WRAP_TAGS = ["tool_call", "tools", "function_calls", "agent_exec"]
_TAG_RE = re.compile(r"<(" + "|".join(_TOOL_WRAP_TAGS) + r")>(.*?)</\1>", re.DOTALL)
_DECODER = json.JSONDecoder()


def _tool_result_message(tool_call_id: str, content: str) -> dict:
    return {"role": "tool", "tool_call_id": tool_call_id, "content": content}


def _tool_result_char_limit(config: "Config") -> int:
    # effective_ctx_window, not the raw field: an unprobed model (ctx_window=0)
    # otherwise got the 2 000-char floor, so every read of a 7 KB file came back
    # head/tail-truncated and a weak model re-read it in a loop.
    from agent.core.context_budget import effective_ctx_window
    return max(2_000, int(effective_ctx_window(config) * 0.30 * 4))


def _read_file_truncation_note(args: dict, call_id: str) -> str:
    """Truncation hint for read_file: point at a line range, the call the model
    already knows — weak models do not reach for retrieve_output and re-read the
    whole file instead."""
    path = str((args or {}).get("path", ""))
    return (f"File too large to show whole. Do NOT re-read it the same way: call "
            f"read_file(path='{path}', start_line=N, end_line=M) for the part you need "
            f"(use grep_code/find_symbol to find N), or retrieve_output(call_id='{call_id}').")


def _extract_json_objects(text: str) -> list[dict]:
    objects = []
    i = 0
    while i < len(text):
        i = text.find("{", i)
        if i == -1:
            break
        try:
            obj, end = _DECODER.raw_decode(text, i)
            if isinstance(obj, dict):
                objects.append(obj)
            i += end - i
        except json.JSONDecodeError:
            i += 1
    return objects


# One edit of edit_file, flat or inside `chunks`: the same names go wrong in both.
# old_text/new_text: Qwen4-35B, three parallel edits in one turn (models-test
# lg-nullable-size, 2026-12-26) — each was rejected and had to be sent again.
_EDIT_FIELD_ALIASES: dict[str, str] = {
    "content": "replacement", "text": "replacement", "new_string": "replacement", "new_text": "replacement",
    "old_string": "anchor", "old_text": "anchor",
    "file_path": "path", "file": "path", "filename": "path",
}

# Maps model output parameter names → actual tool parameter names.
# Local models (Gemma, Qwen, etc.) often use natural language names
# that differ from terse tool definitions.
_PARAM_ALIASES: dict[str, dict[str, str]] = {
    "run_argv": {"command": "argv", "args": "argv"},
    "read_file": {"file_path": "path", "file": "path", "filename": "path"},
    "write_file": {"file_path": "path", "file": "path", "filename": "path", "text": "content", "data": "content"},
    "undo_file": {"file_path": "path", "file": "path"},
    "replace_symbol": {"file_path": "path", "file": "path", "old": "symbol", "replacement": "new_source"},
    "git_blame": {"file_path": "path", "file": "path", "filename": "path"},
    "git_related_files": {"file_path": "path", "file": "path"},
    "analyze_asm": {"file_path": "path", "file": "path"},
    "analyze_binary": {"file_path": "path", "file": "path", "binary": "path"},
    "search_code": {"q": "query", "pattern": "query", "term": "query", "search_term": "query"},
    "search_archive": {"q": "query", "pattern": "query", "term": "query"},
    "recall_facts": {"q": "query", "term": "query"},
    "recall_sessions": {"q": "query", "term": "query"},
    "save_note": {"name": "title", "heading": "title", "content": "body", "text": "body"},
    "rate_session": {"rating": "outcome"},
    "edit_file": {**_EDIT_FIELD_ALIASES, "match": "match_mode"},
}


def _remap_params(name: str, args: dict) -> dict:
    """Rename params from model output names to actual tool param names."""
    aliases = _PARAM_ALIASES.get(name, {})
    if not aliases:
        return args
    remapped = {}
    for k, v in args.items():
        actual = aliases.get(k, k)
        remapped[actual] = v

    # edit_file: auto-wrap flat path+anchor+replacement into chunks array
    if name == "edit_file" and "chunks" not in remapped:
        path_v = remapped.pop("path", None)
        anchor_v = remapped.pop("anchor", None)
        repl_v = remapped.pop("replacement", None)
        if path_v and anchor_v and repl_v is not None:
            chunk = {"path": path_v, "anchor": anchor_v, "replacement": repl_v}
            # Carry over any other top-level fields the model might have set
            for ch_field in ("range_hint", "anchor_sha256", "expect_removed", "expect_added"):
                if ch_field in remapped:
                    chunk[ch_field] = remapped.pop(ch_field)
            remapped["chunks"] = [chunk]

    # edit_file: remap fields inside chunks (model uses content, file_path etc.)
    if name == "edit_file" and "chunks" in remapped:
        # Inject top-level path into chunks that lack it
        top_path = remapped.pop("path", None)
        remapped["chunks"] = [
            dict({} if top_path is None or "path" in ch else {"path": top_path},
                 **{_EDIT_FIELD_ALIASES.get(k, k): v for k, v in ch.items()})
            if isinstance(ch, dict) else ch
            for ch in remapped["chunks"]
        ]

    return remapped


def _try_parse_flat_args(raw: str) -> dict | None:
    """Fallback: parse {key=\"value\", key2=\"value2\"} when JSON fails.

    Character-level parser that handles: escaped chars, unescaped quotes inside
    values (Python docstrings/strings), and model mistakes like trailing \\\" before
    a field separator.
    """
    args: dict = {}
    i = 0
    n = len(raw)
    key_pat = re.compile(r'(\w+)\s*[=:]\s*"')
    while i < n:
        m = key_pat.search(raw, i)
        if not m:
            break
        key = m.group(1)
        i = m.end()  # i now points to char after opening "
        value_chars: list[str] = []
        while i < n:
            c = raw[i]
            if c == '\\' and i + 1 < n:
                next_c = raw[i + 1]
                if next_c == '"':
                    # \" — treat as end-of-value when followed by separator/end
                    # (model mistakenly wrote \" instead of " to close the value)
                    after = raw[i + 2 :]
                    if re.match(r'\s*[,}]', after) or not after.strip():
                        i += 2
                        break
                    value_chars.append('"')
                    i += 2
                elif next_c == 'n':
                    value_chars.append('\n')
                    i += 2
                elif next_c == 't':
                    value_chars.append('\t')
                    i += 2
                else:
                    value_chars.append(next_c)
                    i += 2
            elif c == '"':
                # End of value when followed by separator/end; otherwise unescaped quote inside value
                after = raw[i + 1 :]
                if re.match(r'\s*[,}]', after) or not after.strip():
                    i += 1
                    break
                value_chars.append(c)
                i += 1
            else:
                value_chars.append(c)
                i += 1
        args[key] = ''.join(value_chars)
    return args if args else None


_ARGS_DECODER = json.JSONDecoder(strict=False)     # raw newlines in strings are common


def _args_span(text: str, brace: int) -> tuple[int, bool]:
    """(end, closed) of the ``{…}`` that opens at *brace*.

    Braces inside string values are content, not structure: counting them cut
    ``{"content": "s = '}'…"}`` in the middle, and the cut piece could still
    be repaired into a well-formed call that wrote a truncated file. A quote
    opens a string only where a key or value starts, and closes it only before
    a separator, so quotes and apostrophes inside a value do not count.
    """
    try:
        return _ARGS_DECODER.raw_decode(text, brace)[1], True
    except (json.JSONDecodeError, RecursionError):
        pass
    depth, i, n = 0, brace, len(text)
    quote = ""
    prev = ""       # last non-space character outside strings
    while i < n:
        c = text[i]
        if quote:
            if c == "\\":
                i += 2
                continue
            if c == quote and re.match(r"\s*(?:[,}\]:=]|$)", text[i + 1:i + 64]):
                quote = ""
                prev = c
        elif c in "\"'" and prev in ("{", "[", ",", ":", "="):
            quote = c
        else:
            if c in "{[":
                depth += 1
            elif c in "}]":
                depth -= 1
                if depth == 0:
                    return i + 1, True
            if not c.isspace():
                prev = c
        i += 1
    return n, False


def _parse_text_tool_calls(text: str) -> list[dict] | None:
    """Parse call:function_name{...} text-based tool calls (Gemma 4, some local models)."""
    calls = []
    pos = 0
    call_re = re.compile(r"call:(\w+)\s*\{")
    while (m := call_re.search(text, pos)) is not None:
        brace_start = m.end() - 1
        i, closed = _args_span(text, brace_start)
        pos = i             # a `call:x{` inside an argument is not a call
        if not closed:
            # Cut off mid-call: whatever could be salvaged is not what the
            # model meant to run or write.
            logger.warning("text tool call %s: arguments are cut off, not run", m.group(1))
            continue
        raw = text[brace_start:i]
        try:
            args = _ARGS_DECODER.decode(raw)
        except json.JSONDecodeError:
            q = re.sub(r'(?<=[{,])\s*(\w+)(?=\s*:)', r'"\1"', raw)
            q = q.replace("'", '"')
            q = re.sub(r'(?<=[{,])\s*(\w+)\s*=', r'"\1":', q)
            try:
                args = json.loads(q)
            except json.JSONDecodeError:
                flat = _try_parse_flat_args(raw)
                if flat is not None:
                    args = flat
                else:
                    continue
        calls.append({"name": m.group(1), "arguments": args})
    return calls if calls else None


def _parse_qwen_function_xml(text: str) -> list[dict] | None:
    """Parse Qwen3 <function=name>...<parameter=key>val</parameter>...</function> XML."""
    calls = []
    for m in re.finditer(r"<function=(\w+)>(.*?)</function>", text, re.DOTALL):
        name = m.group(1)
        inner = m.group(2)
        args = {}
        for pm in re.finditer(r"<parameter=(\w+)>(.*?)</parameter>", inner, re.DOTALL):
            args[pm.group(1)] = pm.group(2).strip()
        if args:
            calls.append({"name": name, "arguments": args})
    return calls if calls else None


# Arg values imitated from compacted-history summaries, not real calls: the …
# truncation marker (_short_repr in history_ops), or a spliced trailing `key=`
# left over from a quote-unbalanced summary (e.g. url='…/wiadomosc/202, purpose=').
# Executing them fetches garbage URLs / writes garbage paths, so drop the value —
# the call then fails to parse and the unexecuted-tag nudge handles it.
_TRUNCATED_VALUE_RE = re.compile(r"…|,\s*\w+=$")


def _looks_truncated(val: str) -> bool:
    return bool(_TRUNCATED_VALUE_RE.search(val))


def _parse_agent_exec_args(raw: str) -> dict:
    """Extract key=value pairs from agent_exec args content."""
    args: dict = {}
    # Single-quoted values (handle escaped single-quotes and backslash sequences)
    for pm in re.finditer(r"""(\w+)\s*=\s*'((?:[^'\\]|\\.)*)'""", raw):
        if _looks_truncated(pm.group(2)):
            continue
        args[pm.group(1)] = pm.group(2)
    # Double-quoted values (handle escaped double-quotes)
    for pm in re.finditer(r'(\w+)\s*=\s*"((?:[^"\\]|\\.)*)"', raw):
        if pm.group(1) not in args and not _looks_truncated(pm.group(2)):
            args[pm.group(1)] = pm.group(2)
    # Integer values
    for pm in re.finditer(r"""(\w+)\s*=\s*(\d+)""", raw):
        key = pm.group(1)
        if key not in args:
            val = pm.group(2)
            args[key] = int(val) if val.isdigit() else val
    # Bare-word values (include path chars: "path=a/b.py" must not truncate to "a")
    for pm in re.finditer(r"""(\w+)\s*=\s*([\w./~-]+)""", raw):
        key = pm.group(1)
        if key not in args:
            args[key] = pm.group(2)
    return args


def _parse_agent_exec_xml(text: str) -> list[dict] | None:
    """Parse <agent_exec tool="name" args="..."/> (self-closing) or open-tag format.

    Also handles malformed tags where the args attribute is unclosed (no terminating ")
    — common when args contain complex code with embedded escaped double-quotes.
    """
    calls = []
    seen_starts: set[int] = set()

    # Primary: properly closed args="..." attribute
    for m in re.finditer(
        r'<agent_exec\s+tool="(\w+)"\s+args="((?:[^"\\]|\\.)*?)"\s*/?>',
        text,
    ):
        name = m.group(1)
        args = _parse_agent_exec_args(m.group(2))
        if args:
            calls.append({"name": name, "arguments": args})
        seen_starts.add(m.start())

    # Fallback: malformed — args=" present but attribute is never closed with "
    # (e.g. new_source contains escaped \" throughout and the closing "> is missing)
    for m in re.finditer(r'<agent_exec\s+tool="(\w+)"\s+args="', text):
        if m.start() in seen_starts:
            continue
        name = m.group(1)
        raw_content = text[m.end():]
        args = _parse_agent_exec_args(raw_content)
        if args:
            calls.append({"name": name, "arguments": args})

    return calls if calls else None


_CODE_REGION_RE = re.compile(
    r"```.*?(?:```|\Z)"      # fenced block; tolerate an unterminated one
    r"|~~~.*?(?:~~~|\Z)"
    r"|`[^`\n]*`",            # inline code, single line only
    re.DOTALL,
)
_FENCED_CALL_LEAD_IN = 300   # chars of prose a real fenced call may follow


def _without_quoted_json(text: str) -> str:
    """*text* without code regions, unless the message is a fenced call.

    Some models do send their call in a ``` block, as the end of the message
    after at most a short lead-in. JSON quoted anywhere else is an example in an
    answer, and running it would be running something nobody asked for.
    """
    regions = list(_CODE_REGION_RE.finditer(text))
    if not regions:
        return text
    prose = _CODE_REGION_RE.sub("", text)
    if not text[regions[-1].end():].strip() and len(prose.strip()) <= _FENCED_CALL_LEAD_IN:
        return text
    return prose


def _parse_raw_tool_calls(text: str) -> list[dict] | None:
    calls = []
    for m in _TAG_RE.finditer(text):
        for obj in _extract_json_objects(m.group(2)):
            if "name" in obj:
                args = obj.get("arguments") or obj.get("parameters") or {}
                calls.append({"name": obj["name"], "arguments": args})
    if not calls:
        for obj in _extract_json_objects(_without_quoted_json(text)):
            if "name" in obj and ("arguments" in obj or "parameters" in obj):
                args = obj.get("arguments") or obj.get("parameters") or {}
                calls.append({"name": obj["name"], "arguments": args})
    # Fallback: try call:function_name{...} format
    if not calls:
        calls = _parse_text_tool_calls(text) or []
    # Fallback: Qwen3 <function=name><parameter>...</parameter></function> XML
    if not calls:
        calls = _parse_qwen_function_xml(text) or []
    # Fallback: <agent_exec tool="name" args="key='val', ..."> format
    if not calls:
        calls = _parse_agent_exec_xml(text) or []
    return calls if calls else None


class _FakeToolCall:
    def __init__(self, name: str, arguments: dict):
        self.id = f"call_{uuid.uuid4().hex[:8]}"
        self.function = type("F", (), {"name": name, "arguments": json.dumps(arguments)})()


def _accepts_underscore_confirmed(fn) -> bool:
    try:
        return "_confirmed" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _refused(result: dict, why: str) -> dict:
    """Turn a pending-confirmation result into a final refusal for the model."""
    out = dict(result)
    out.pop("requires_confirm", None)
    out["requires_confirmation"] = True
    out["approval"] = "denied"
    out["error"] = f"{result.get('error') or 'Confirmation required'} — {why}, so it did not run."
    return out


async def _invoke_tool(name: str, fn, args: dict, config, purpose: str = ""):
    """Run a tool, asking the user to approve it when it refuses pending confirmation.

    A tool signals the refusal with ``requires_confirm`` in its result dict (a
    destructive argv, ``confirm_create``). Approval is scoped to this one call:
    the retry carries ``_confirmed=True``, which the tool honours once, and the
    model cannot set it — ``execute_tool`` strips it from model-supplied args.
    Without a registered asker, or on any answer that is not an explicit "Allow
    once", the refusal stands. Fail closed.
    """
    loop = asyncio.get_running_loop()

    # Async tools (e.g. spawn_agents, ask_internet) are registered as coroutine
    # functions; await them on the loop. Sync tools run in a thread so blocking
    # I/O never stalls the event loop. (Running an async fn via run_in_executor
    # would just return an un-awaited coroutine that then fails to serialise.)
    async def _call(call_args: dict):
        if inspect.iscoroutinefunction(fn):
            return await fn(**call_args)
        # With our context: the session's state and permission scopes are in it.
        ctx = contextvars.copy_context()
        r = await loop.run_in_executor(None, lambda: ctx.run(fn, **call_args))
        if inspect.isawaitable(r):
            r = await r
        return r

    result = await _call(args)
    if not (isinstance(result, dict) and result.get("requires_confirm")):
        return result
    if config is None or not _accepts_underscore_confirmed(fn):
        return _refused(result, "no approval channel for this call")

    from agent.security import permissions as _perms
    if not _perms.has_asker():
        # Headless (`agent run`, a sub-agent): nobody can answer, so say that
        # rather than reporting a refusal the user never made.
        return _refused(result, "there is no interactive UI to approve it")
    detail = str(result.get("error") or f"{name} requires confirmation")
    question = detail
    argv = args.get("argv")
    if isinstance(argv, list):
        import shlex
        question += "\nCommand: " + shlex.join(str(a) for a in argv)
    question += _perms.purpose_line(purpose, config)
    if not await _perms.confirm_action(question, config):
        return _refused(result, "the user did not approve it")

    logger.warning("confirmed: %s approved once by the user", name)
    retried = await _call({**args, "_confirmed": True})
    if isinstance(retried, dict) and retried.get("requires_confirm"):
        return _refused(result, "the tool still required confirmation")  # never loop
    return retried


async def pre_tool_gates(name: str, args: dict, config: "Config | None",
                         call_id: str | None = None,
                         purpose: str = "") -> tuple[dict | None, str]:
    """Every policy gate a tool call passes before it runs, in order:
    permission policy → pre-tool hooks → action classifier.

    → (denial result or None, classifier note to append to the result or "").
    Shared by execute_tool and every path that writes on the model's behalf
    without a real tool call (narration fallback) — one gate, no side doors.
    *purpose* (the model's stated reason) is shown to a human who is asked, and
    reaches neither the hooks nor the classifier.
    """
    # Permission policy: allow / ask / deny per tool + primary argument. Runs
    # after argument validation (so the prompt shows the real arguments) and
    # before hooks and the tool itself. It can only narrow — the sandbox, fs
    # gate, deny globs and air-gap all sit below and are untouched by a verdict.
    _decision = None
    if config is not None:
        try:
            from agent.security import permissions as _perms
            _decision = await _perms.check(name, args, config, purpose=purpose)
        except Exception:
            logger.exception("permission check failed for %s", name)
            _decision = None
        if _decision is not None and not _decision.allowed:
            logger.warning("permission denied: %s (%s)", name, _decision.reason)
            return _perms.denial_result(name, _decision), ""

    # Pre-tool hooks: a blocking hook (non-zero exit) denies the call before
    # the tool runs. User-authored shell from [[hooks.entries]].
    try:
        from agent.core import hooks as _hooks
        _allow, _hmsg = await _hooks.run_pre_tool(config, name, args)
    except Exception:
        # Fail closed. A hook is a gate somebody configured on purpose; if the
        # machinery around it breaks, "the gate did not run" must not read as
        # "the gate said yes". No hooks configured never reaches this branch.
        logger.exception("pre_tool hook machinery failed for %s; call denied", name)
        _allow = False
        _hmsg = ("pre_tool hooks could not be evaluated (internal error, see the "
                 "agent log); the call was not run")
    if not _allow:
        return {"error": _hmsg, "tool": name, "blocked_by_hook": True}, ""

    # Action classifier (optional, [classify]): a local model scores the call;
    # a verdict can add a note, ask, or deny — never allow what was refused above.
    if config is not None and getattr(getattr(config, "classify", None), "mode", "off") != "off":
        try:
            from agent.classify import guard_tool_call
            return await guard_tool_call(config, name, args, _decision, call_id=call_id,
                                         purpose=purpose)
        except Exception:
            logger.exception("classifier gate failed for %s (ignored)", name)
    return None, ""


async def execute_tool(tool_call, config: "Config | None" = None) -> str:
    from agent import failure_report as _fr
    from agent.tools import get_tool, get_schemas
    from agent.tools.rules import get_rules

    name = tool_call.function.name
    raw_args = tool_call.function.arguments or "{}"
    args: dict
    rules = get_rules()

    try:
        args = json.loads(raw_args)
        if not isinstance(args, dict):
            raise json.JSONDecodeError("arguments must be a JSON object", raw_args, 0)
    except json.JSONDecodeError as e:
        args = {}
        rules.record_tool_usage(name, False)
        _fr.report("invalid_tool_call", {
            "tool": name,
            "reason": "args_json_decode_error",
            "raw_arguments": raw_args,
            "error": f"{type(e).__name__}: {e}",
            "tool_call_id": getattr(tool_call, "id", None),
        }, config=config)
        return json.dumps({"error": f"Invalid JSON arguments: {e}"})

    _purpose = ""
    if isinstance(args, dict):
        _purpose = str(args.pop("purpose", "") or "")
        # Underscore arguments are harness-only (`_confirmed` is set by the
        # post-approval retry, `_from_user` by slash commands), never the model's.
        args = {k: v for k, v in args.items() if not str(k).startswith("_")}

    logger.debug("execute_tool: %s  args=%s", name, args)

    # Single remap point for every call path (native tool_calls and text-parsed
    # alike) — handles aliases and edit_file flat→chunks auto-wrapping. Text
    # parsers deliberately return raw model names; remapping only happens here.
    args = _remap_params(name, args)

    fn = get_tool(name)
    if fn is None:
        logger.warning("execute_tool: unknown tool %r", name)
        rules.record_tool_usage(name, False)
        _fr.report("invalid_tool_call", {
            "tool": name,
            "reason": "unknown_tool",
            "arguments": args,
            "raw_arguments": raw_args,
            "known_tools": sorted(s["function"]["name"] for s in get_schemas()),
            "tool_call_id": getattr(tool_call, "id", None),
        }, config=config)
        return json.dumps({"error": f"Unknown tool: {name}"})

    needs_approval, approval_reason = rules.check_approval(name, args)
    if needs_approval:
        rules.record_tool_usage(name, False)
        return json.dumps({"error": approval_reason, "requires_approval": True, "tool": name})

    _schemas_map = {s["function"]["name"]: s["function"] for s in get_schemas()}
    if name in _schemas_map:
        params = _schemas_map[name].get("parameters", {})
        required = params.get("required", [])
        missing = [r for r in required if r not in args]
        if missing:
            rules.record_tool_usage(name, False)
            _fr.report("invalid_tool_call", {
                "tool": name,
                "reason": "missing_required_args",
                "missing": missing,
                "arguments": args,
                "tool_call_id": getattr(tool_call, "id", None),
            }, config=config)
            return json.dumps({
                "error": f"Missing required arguments: {', '.join(missing)}",
                "tool": name
            })
        allowed = set(params.get("properties", {}).keys())
        if allowed:
            unknown = [k for k in args if k not in allowed]
            if unknown:
                logger.warning("execute_tool: %s stripping unknown args %s", name, unknown)
                # Repaired, not failed — but keep the evidence flowing so the
                # failure data still shows which arg shapes models get wrong.
                _fr.report("repaired_tool_call", {
                    "tool": name,
                    "reason": "stripped_unknown_args",
                    "unknown": unknown,
                    "arguments": args,
                    "tool_call_id": getattr(tool_call, "id", None),
                }, config=config)
                args = {k: v for k, v in args.items() if k in allowed}

    _blocked, _cls_note = await pre_tool_gates(name, args, config,
                                               call_id=getattr(tool_call, "id", None),
                                               purpose=_purpose)
    if _blocked is not None:
        rules.record_tool_usage(name, False)
        return json.dumps(_blocked)

    try:
        result = await _invoke_tool(name, fn, args, config, _purpose)

        if isinstance(result, dict):
            rules.log_action(name, args, result)
            result = _maybe_add_refactor_hints(name, result, config)
            result = _maybe_add_tool_hints(name, args, result)
            result = _record_attempt(name, args, result, _purpose)

        serialised = json.dumps(result, ensure_ascii=False)

        # Mask secrets before the output enters context, the output store, or
        # truncation — so neither the live result nor a retrieve_output() of the
        # stored full copy can leak credentials.
        if config is None or getattr(config.security, "redact_tool_output", True):
            from agent.security.redaction import redact
            serialised = redact(serialised, config)

        # Nothing outside the harness may forge the source marker: reading this
        # repository, or a page that quotes it, would otherwise hand the model a
        # line that reads as ours (see core/markers.py).
        from agent.core import markers as _markers
        serialised = _markers.neutralize(serialised)

        # Banner-wrap untrusted tool output (MCP/web) that contains prompt-injection
        # shapes, before it enters context/store. Local tools pass through.
        from agent.security.injection_scan import guard_tool_output
        serialised, _inj = guard_tool_output(name, serialised, config, args)
        if _inj:
            logger.warning("injection guard: %s flagged %s", name, _inj)

        # Post-tool hooks (advisory): e.g. lint/format after an edit. Non-zero
        # exits surface to the model as a trailing note so it can react (fix a
        # lint error it just introduced). Failures never fail the tool call.
        try:
            from agent.core import hooks as _hooks
            _notes = await _hooks.run_post_tool(config, name, args, serialised)
        except Exception:
            logger.debug("post_tool hook run failed (ignored)", exc_info=True)
            _notes = []
        if _notes:
            serialised = serialised + "\n\n[hook notes]\n" + "\n".join(_notes)
        if _cls_note:
            serialised = serialised + "\n\n" + _cls_note

        logger.debug("execute_tool: %s  result_len=%d", name, len(serialised))

        # Output-store truncation: store full result, return head+tail envelope
        limit = _tool_result_char_limit(config) if config else 16_000
        if config and config.output_store.truncation_threshold > 0:
            limit = config.output_store.truncation_threshold

        if len(serialised) > limit:
            rules.record_tool_usage(name, True)
            store = _get_output_store(config)
            call_id = _make_call_id()
            store.store(call_id, serialised)
            truncated, _ = store.truncate(serialised)
            return json.dumps({
                "truncated": True,
                "call_id": call_id,
                "content": truncated,
                "original_length": len(serialised),
                "original_lines": serialised.count("\n") + 1,
                "head_chars": store.head_chars,
                "tail_chars": store.tail_chars,
                "note": (_read_file_truncation_note(args, call_id) if name == "read_file" else
                         "Output too large. Use retrieve_output(call_id='%s') to get full result or specific range." % call_id),
            }, ensure_ascii=False)

        rules.record_tool_usage(name, True)
        return serialised

    except PathAccessDenied as e:
        # Policy refusal, not a crash: no traceback, no failure report. The
        # message tells the model how to proceed ($AGENT_TMP or a grant).
        logger.warning("execute_tool: %s denied path: %s", name, e)
        rules.record_tool_usage(name, False)
        return json.dumps({"error": str(e), "tool": name, "error_type": "PathAccessDenied"})

    except Exception as e:
        logger.error("execute_tool: %s raised %s: %s\n%s", name, type(e).__name__, e, traceback.format_exc())
        rules.record_tool_usage(name, False)
        _fr.report_exception(e, kind="tool_exception", context={
            "tool": name,
            "arguments": args,
            "tool_call_id": getattr(tool_call, "id", None),
        }, config=config)
        return json.dumps({"error": str(e), "tool": name, "error_type": type(e).__name__})


_EDIT_TOOL_NAMES = {"edit_file", "write_file", "patch_file", "replace_text", "replace_symbol"}


def _extract_edited_paths(tool_name: str, result: dict) -> list[str]:
    """Extract file paths touched by a successful edit tool call."""
    paths: list[str] = []
    if tool_name == "write_file":
        p = result.get("ok")
        if isinstance(p, str):
            paths.append(p)
    elif tool_name in ("patch_file", "replace_text", "replace_symbol"):
        p = result.get("path") or result.get("ok")
        if isinstance(p, str):
            paths.append(p)
    elif tool_name == "edit_file":
        for entry in result.get("applied", []):
            if isinstance(entry, dict):
                p = entry.get("path")
                if isinstance(p, str) and p not in paths:
                    paths.append(p)
    return paths


def _maybe_add_tool_hints(tool_name: str, args: dict, result: dict) -> dict:
    """Append just-in-time routing hints (wrong tool for the job, blind paging)."""
    try:
        from agent.core.tool_hints import tool_hints
        hints = tool_hints(tool_name, args, result)
        if hints:
            # One line per fired hint, so a run's log shows which hints the model saw.
            for h in hints:
                logger.info("tool-hint fired after %s: %s", tool_name, h[:160])
            result = dict(result)
            result["_hints"] = list(result.get("_hints") or []) + hints
    except Exception:
        # Advisory only — a bug here must never fail the call, but log it so it
        # does not become a silent permanent no-op.
        logger.debug("tool-hint generation failed for %s (ignored)", tool_name, exc_info=True)
    return result


def _record_attempt(tool_name: str, args: dict, result: dict, purpose: str) -> dict:
    """Log the call in the session attempt ledger; remind the model of repeats.

    The reminder carries the earlier outcomes, so a model that lost them to
    compaction learns the result without needing a different call to find out.
    """
    try:
        from agent.core import attempt_ledger
        from agent.core.tool_hints import attempt_hint
        entry = attempt_ledger.record(tool_name, args, result, purpose)
        hint = attempt_hint(entry)
        if hint:
            result = dict(result)
            result["_hints"] = list(result.get("_hints") or []) + [hint]
    except Exception:
        logger.debug("attempt ledger failed for %s (ignored)", tool_name, exc_info=True)
    return result


def _maybe_add_refactor_hints(tool_name: str, result: dict, config) -> dict:
    """Append refactor-hint notes to edit-tool results when thresholds crossed."""
    if tool_name not in _EDIT_TOOL_NAMES:
        return result
    if result.get("error") or result.get("dry_run"):
        return result
    try:
        from agent.tools.files.hint import check_refactor_hint
        hints = []
        for path in _extract_edited_paths(tool_name, result):
            h = check_refactor_hint(path, config)
            if h:
                hints.append(h)
        if hints:
            result = dict(result)
            result["_hints"] = hints
    except Exception:
        # Hints are advisory — never fail the edit over them, but log so a bug
        # in the hint path doesn't become a silent permanent no-op.
        logger.debug("refactor-hint generation failed for %s (ignored)", tool_name, exc_info=True)
    return result


def _get_output_store(config: "Config | None" = None):
    """Get or lazily init the global output store."""
    from agent.core.output_store import get_store, init_store
    try:
        return get_store()
    except RuntimeError:
        cfg = config.output_store if (config and config.output_store) else None
        return init_store(cfg)


def _make_call_id() -> str:
    return uuid.uuid4().hex[:12]
