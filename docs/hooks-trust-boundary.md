# Hook trust-boundary spec (S4)

Status: **implemented** (2026-07-31). D1–D4 are in the code:
`security/hook_trust.py` (fingerprint + approval store + `/hooks`),
`config/loader.py::_stamp_hook_origin` (origin tagging), `core/hooks.py`
(`_matching` trust filter, quarantined bypass, `_attribute` prefix + redaction).
Tests: `tests/unit/test_hook_trust.py`. Item 6 below (project-layer `[security]`
overrides) is still open.

Scope: `core/hooks.py` (pre_tool / post_tool shell hooks) and the trust level
of the config layers that can define them. Written against the current code,
which — unlike the assumption in PLAN_STRONG — already ships *active* hooks:
a `block=true` pre_tool hook denies the call on non-zero exit, and post_tool
output surfaces as a transient note.

## Finding 0 (live vulnerability — FIXED 2026-07-31)

`cli/main.py` loads `<project_root>/agent.toml` as a config layer, and the
`hooks` section is merged from every layer. Therefore **cloning a hostile
repo that contains an `agent.toml` with `[[hooks.entries]]` and running the
agent inside it executes attacker-authored shell on the first tool call** —
no sandbox (hooks run un-sandboxed in the project dir, with the user's full
environment), no prompt, no injection needed.

The same merge path let a project config weaken `[security]`
(`write_deny_globs = []`, `require_sandbox = false`, `redact_tool_output =
false`, …). **Also fixed, 2026-07-31** — see hand-off item 6: those settings
now clamp to "may only tighten" rather than requiring approval.

## Decisions

### D1 — May pre_tool block a call? **Yes** (status quo, kept)

Non-zero exit from a `block=true` pre_tool hook denies the call and returns
the hook's output to the model as the error. This mirrors Claude Code and is
already shipped; nothing changes.

**Constraint**: hooks must never gate security-suite internal operations
(secaudit, verify, evolve, injection_scan). Today those runners invoke
subprocess/fs directly rather than going through `execute_tool()`, so the
property holds structurally. Lock it in with a test: a `tools = ["*"]`,
always-failing, `block=true` hook must not prevent `secaudit` from
completing its scan. If a future refactor routes suite operations through
the tool layer, they must set the same internal-bypass flag the permission
model uses (`_internal_security=True`, see docs/permissions-design.md) and
hooks must honor it.

### D2 — May hook stdout inject into the conversation? **Yes, marked, never as a role**

- pre_tool block output: returned as the *tool error* for the denied call —
  already clearly attributed ("blocked by hook X"), model-visible by design
  so it can re-plan. Keep, but always prefix with the hook's identity:
  `[hook pre_tool:<first 40 chars of command>] <output>`.
- post_tool output (non-zero exit): surfaces as a transient note — the
  existing system-reminder-style channel. Keep. It must never be injected as
  a `user` or `assistant` message, and the note must carry the same
  `[hook post_tool:…]` attribution prefix so the model can weigh it as
  environment feedback, not instruction.
- Hook output is *data crossing into the context*, so it goes through the
  same redaction pass as tool output (`redact_tool_output`) before
  injection. A hook that cats a secret file must not paste the secret into
  the conversation.

### D3 — Config trust levels: **project-layer hooks require one-time approval by content hash**

- Hooks from the user layers (`~/.config/agent/agent*.toml`) are trusted:
  the user wrote them.
- Hooks from the **project layer** (`<project_root>/agent.toml` or any path
  passed as `extra_path`) are untrusted input — attacker-controlled in any
  cloned repo.
- Rule: at config load, each project-layer hook entry is fingerprinted:
  `sha256(event + "\0" + command + "\0" + ",".join(tools) + "\0" + str(block))`.
  A project hook only becomes active if its fingerprint is present in the
  user-level approval store `~/.config/agent/approved_hooks.json`
  (**user-level on purpose** — an approval store inside the repo would be
  attacker-writable, defeating the point).
- Unapproved project hooks: **not executed**, surfaced once per session as a
  warning listing event/tools/command, with the exact `/hooks approve`
  command to run. Approval is interactive and shows the full command text.
  Any edit to the hook changes its hash and re-requires approval.
- No auto-approve config knob. A knob would immediately become the thing
  hostile READMEs tell users to set.

### D4 — Ultrasecure mode: **quarantined side fires no hooks**

Hooks run on the privileged side only. The quarantined `ask_internet`
subagent's tool calls never consult the hooks config: hooks are user
automation with full-environment shell access, and the quarantined side
exists precisely because its inputs are hostile. Letting quarantined events
trigger privileged-side shell would tunnel straight through the boundary.
(Symmetric with the permission-model decision that quarantined-side calls
skip permission rules — the broker's fixed tool surface is the whole
policy there.)

### D5 — Execution: **hooks run in the shell-tool sandbox** (2026-10-06)

Source audit finding (MEDIUM): `create_subprocess_shell` ran hooks on the host
with the full agent env. Hooks now go through `security.runner.run(["sh","-c",
cmd])`: bwrap/firejail + seccomp, rlimits, cwd = project root, env scrubbed by
`security.env_allow`/`env_deny_patterns` plus the HOOK_*/TOOL_* context vars.
Network only when `security.network = "on"`. No sandbox available → launch
fails → a blocking hook denies (fail closed). Hooks needing host paths outside
the project or secrets in env no longer work; that is the point.

### D6 — pre_turn: **a hook may refuse a user prompt before any model sees it** (2026-11-11)

`event = "pre_turn"` fires once per user turn, before the prompt is stored or
sent. Env: `USER_PROMPT` (up to 100 000 bytes; `USER_PROMPT_TRUNCATED` is set when
it was cut), `TURN_SOURCE`, `LLM_MODEL`, `LLM_BASE_URL` (no `TOOL_*`; `tools`
globs are ignored). Intended use: a local check on what leaves
the machine, e.g. refuse a prompt naming a customer when the endpoint is not local.

- `block = true` + non-zero exit, launch failure or timeout → turn refused.
  History, session file and model are untouched.
- The hook's output goes to the **user only**. It is not added to the
  conversation, so D2 does not apply and the refused text cannot reach a model
  through its own refusal.
- D3 (project hooks need approval), D4 (quarantined side fires none) and D5
  (sandboxed) apply unchanged.
- Mid-turn injected messages are not re-checked; the gate is on turn start.

### D7 — Engine failure: **deny** (2026-11-11)

An exception inside the hook machinery itself (as opposed to inside a hook)
denies the tool call / refuses the turn. Previously pre_tool logged at debug
level and allowed.

## Implementation hand-off (mechanical)

1. `security/` or `core/hooks.py`: fingerprint function + origin tagging.
   Loader tags each `HookConfig` with `origin: "user" | "project"` (loader
   knows which file each layer came from; thread it through `_coerce_hooks`).
2. Approval store `~/.config/agent/approved_hooks.json` (create 0600),
   `/hooks` command: list (with origin + approval state), `approve <n>`,
   `revoke <n>`. Follow `path_grants.py` persistence idioms.
3. `_matching()` in `core/hooks.py`: skip unapproved project-origin entries;
   collect them for the once-per-session warning.
4. Attribution prefixes (D2) + redaction pass on hook output before it
   reaches the model/notes.
5. Tests: hostile-repo fixture (project agent.toml with a `block=true`
   `tools=["*"]` hook writing a marker file) — assert hook does not run and
   warning fires; approval flow round-trip; hash invalidation on edit;
   secaudit-unblocked test (D1); quarantined-side no-hooks test (D4).
6. ~~Follow-up issue (separate from hooks): project-layer `[security]`
   overrides — decide clamp-or-approve with the same fingerprint machinery.~~
   **DONE 2026-07-31**: decided *clamp*, not approve — these are values, not
   executable shell, so each governed field has a defined stricter direction
   and a project layer's value is kept only if it moves that way. See
   `config/loader.py::_clamp_project_security` and
   `tests/unit/test_security_layer_clamp.py`.
