# Permission model design (S1)

Status: **implemented** (`security/permissions.py`, enforced in
`core/tool_calls.execute_tool`, config in `[permissions]`, runtime rules in
`.agent/permissions.json`, `/permissions` command in all three UIs).

Deviations from the design as written, and why:

- **Narrowing invariant is tested semantically, not by call order.** The design
  asked for a "permission engine was never invoked" assertion on mode-blocked
  calls. Air-gap and the fs gate are enforced *inside* the tool bodies, which run
  after `execute_tool`'s policy check, so a call-order assertion would encode the
  opposite of the truth. The property that matters is unchanged and is what the
  tests pin: an `allow` verdict grants nothing those layers refuse.
- **`ask` needs a registered asker.** UIs call `permissions.set_asker()`. All
  three interactive UIs now do: readline (numbered menu), HTTP/browser (buttons
  over SSE, answered via `POST /api/permission`), and Textual (`PermissionScreen`
  modal, keys `1`–`4`, Esc denies, visible countdown). The HTTP *sidecar* serves
  `/api/permission` too, but registers its asker **only when none exists** — it
  is a companion view, and the primary UI's modal must keep ownership rather than
  two surfaces racing for the same future. That makes the sidecar the answer path
  for `--ui simple`, where there was none. With no asker at all — headless
  `agent run` — an `ask` verdict resolves to deny, per the fail-closed rule, and
  `run` warns about that up front (`permissions.unanswerable_asks`) rather than
  letting it surface as a mid-run tool error. No flag turns `ask` into `allow`
  for an unattended run; that is the exact path the ask flow exists to close.
  Every non-answer path
  yields deny too: timeout, Esc, a screen that cannot be shown, or the app
  unmounting (which clears the asker, so `has_asker()` never lies about a prompt
  nobody can see).
- **Config-layer merge is bespoke.** Permission rules cannot use the ordinary
  list-replace layer merge — a project layer declaring one rule would silently
  drop the user's entire rule set. `_merge_permissions` concatenates every
  layer's rules, later layers first (first match wins), and strips project-layer
  `allow` verdicts and any project attempt to loosen `default`.

## Problem

The security suite is strong at scan/audit (secaudit, review, verify, evolve)
and at coarse confinement (sandbox, write/read-deny globs, path grants,
air-gap, ultrasecure). What's missing is *interactive permissioning* between
those extremes: per-tool allow/ask/deny rules with argument-level matching,
like Claude Code's permission rules or Codex's approval modes. Today a tool
is either callable or it isn't.

## Non-goals

- Not a replacement for the sandbox, fs gate, or deny globs. Those are
  enforcement layers below the LLM; permission rules are a *policy* layer
  that decides whether a tool call is attempted at all.
- No UI redesign: the ask flow reuses the existing `ask_user` signal path
  (Textual, HTML, and remote-relay Q/A plumbing already exist).
- No per-model or per-session-type rules in v1. One rule set, three verdicts.

## Rule grammar

Config lives in `[permissions]` (SecurityConfig sibling, own section — it is
policy, not sandbox mechanics):

```toml
[permissions]
default = "allow"          # verdict when no rule matches: allow | ask | deny
                           # ("allow" preserves current behavior; setting
                           #  "ask" turns the agent into approve-every-tool)

[[permissions.rules]]
tool = "run_argv"           # tool-name glob (fnmatch): "run_argv", "web_*", "*"
match = "git push*"         # optional arg matcher (see below)
verdict = "ask"             # allow | ask | deny
reason = "pushes publish"   # optional; shown in the ask prompt / deny error
```

### Matching semantics

- **Evaluation order**: rules are evaluated in config order, **first match
  wins**. No implicit specificity ranking — explicit order is auditable and
  trivially testable. `default` applies when nothing matches.
- **`tool`**: fnmatch glob against the tool name. Required.
- **`match`**: optional, matched against the tool's *primary argument*:
  - `run_argv` → the argv list joined with spaces, matched as a **glob** by default;
    prefix with `re:` for a regex (`match = "re:^git\\s+push"`). Glob
    default because regex-by-default invites catastrophic mistakes
    (`.` matching everything).
  - file tools (`edit_file`, `write_file`, `read_file`, …) → the `path`
    argument, root-relative, glob only (`match = "src/**"`). Regex on paths
    is refused at config-load time — paths are what globs are for. The path is
    normalised first (`./`, `..`, absolute, symlinks). `edit_file` is judged on
    every file its chunks name; the strictest verdict decides the call.
  - `ask`/`deny` rules match any spelling of the target (for a command: also
    with its line breaks removed); `allow` rules match only the resolved one.
  - tools with no natural primary argument: `match` is a config error,
    caught at load (fail loud, not silently-never-matching).
- The primary-argument table is a static dict in code
  (`PERMISSION_MATCH_ARG: dict[str, str]`), not config — which argument is
  "primary" is a property of the tool, not user policy.

### Verdicts

- `allow` — proceed.
- `deny` — the tool call fails with a structured error naming the rule and
  its `reason`; the model sees it and can re-plan. Not silent.
- `ask` — fire the ask flow (below). Timeout/no-answer resolves to **deny**
  (fail closed).
  When the model gave a `purpose` for the call, the question ends with it, on one
  line marked "not verified". Only the human sees it: rules, hooks and the action
  classifier do not, or the model could talk a risky call into looking safe.

## The built-in baseline

Rules shipped in code (`permissions.builtin_rules()`), appended at the
**lowest** precedence — after session grants, `.agent/permissions.json`, and
every config layer. A configured rule about the same call always wins, so
`tool = "run_argv", match = "git push*", verdict = "allow"` overrides the
baseline exactly as it reads. `[permissions] builtin_rules = false` removes it;
a project layer may turn it on, never off (same narrowing rule as everything
else from a cloned repo).

Without it this layer was a mechanism with no content: `rules = []` and
`default = "allow"` meant nothing was ever asked, and every claim about the
agent behaving carefully was a claim about the model's weights rather than
about this codebase.

**Inclusion criterion, and the only one: the action cannot be undone, or its
effect leaves this machine.** Force-push, remote branch deletion, history
rewrite, `git clean -f`, `git config` of hooks/aliases, sudo, raw egress
(curl/wget/ssh/scp/nc), publish to a registry, infrastructure apply/destroy,
recursive force delete, scheduled work, saved-command deletion. The command
rules cover `run_argv` and `run_argv_bg` alike.

Deliberately excluded, and the reasons matter as much as the list:

- **Reading secret files** — `read_deny_globs` already refuses at the fs gate.
  A prompt for a call that is about to be blocked anyway is pure noise.
- **`git reset --hard`** — the reflog and the checkpoint journal both recover it.
- **Ordinary `web_fetch`** — the query gate already sanitises it, and gating the
  agent's own gated egress costs utility for nothing. The baseline covers the
  *bypass* path (`curl`, `ssh`) instead, which the query gate never sees.
- **`npm install`, builds, tests, plain `git push`** — routine.

The failure mode being designed against is alarm fatigue. A baseline that fires
on work people do fifty times a day trains them to approve without reading, and
a rule set that is approved without reading is worse than no rule set, because
it produces a safety claim nothing is honouring.

Every rule is `ask`, never `deny`: each is something the owner legitimately
does. The point is that it surfaces, not that it is impossible — the local-first
owner may always reconfigure their own agent, and pretending otherwise would be
the theatre this design avoids elsewhere.

With no interactive asker (`agent run`, CI) an `ask` resolves to deny.
`unanswerable_asks()` reports the baseline as **one summary line** rather than
enumerating fifteen raw regexes, so the rules the user actually wrote stay
visible in the warning.

## Hidden characters in commands

Independent of the rule list. For `run_argv`, `run_argv_bg`, `remote_exec` and
`serial_send`, an `allow` verdict becomes `ask` when any string argument carries
a character that renders as nothing or repaints the line: Unicode categories
`Cf` (zero-width, bidi overrides, tag characters, BOM), `Cc` other than tab /
newline / CR (ESC, backspace), every space other than U+0020, and the blank
fillers U+115F, U+1160, U+3164, U+FFA0, U+2800.

- An explicit `allow` rule or session grant does not bypass it; `deny` stays `deny`.
- The question shows each such character as `<U+XXXX>` and names the code points
  in the reason, so what is approved is what runs.
- No asker (`agent run`, cron) → deny, like any other `ask`.
- No config switch. `/permissions yolo` still answers it, as it answers every ask.

## Composition with existing modes — the narrowing invariant

**Invariant: permission rules can only narrow, never widen.** Enforced
structurally, not by config validation:

```
tool call → mode gates (ultrasecure / air-gap / sandbox / deny-globs)
          → permission rules (allow | ask | deny)
          → execution
```

Permission evaluation runs *after* the existing gates, and its `allow`
verdict merely means "no additional restriction". Concretely:

- **Air-gap**: a rule `tool = "web_fetch", verdict = "allow"` changes
  nothing — airgap already refused the call before rules were consulted.
  There is no code path where a permission verdict re-enables an egress
  the air-gap layer blocked.
- **Ultrasecure**: same ordering on the privileged side. On the quarantined
  (broker) side, permission rules are **not consulted at all** — the
  quarantined agent's tool surface is fixed by the broker, and letting
  repo-level config alter it would hand page content an indirect knob.
  (Mirrors the S4 decision that quarantined-side events fire no hooks.)
- **Write/read-deny globs, path grants**: unaffected; they gate the fs layer
  below rules. A rule can `deny` a path the fs gate would have allowed —
  never the reverse.

The invariant gets a dedicated test: for every mode-blocked call, assert the
permission engine was never even invoked (call-order test, not just outcome).

### Security-suite internal calls

Tool calls issued by the security suite itself (secaudit, verify, evolve
runners) bypass `ask`/`deny` rules — same reasoning as S4's "hooks must not
block audit internals": a repo-shipped config must not be able to blind the
audit that would catch it. Bypass is keyed on an internal call-site flag
(`_internal_security=True` threaded from the suite's executors), never on
anything the model or config controls.

## Ask flow

Reuses the existing `ask_user` signal path end-to-end:

- Question: tool name, the matched rule's `reason`, and a compact rendering
  of the arguments (command string / path). Argument rendering passes through
  the existing redaction layer first — an ask prompt must not leak a secret
  the tool output would have had masked. A long argument shows both ends and
  how many characters are not shown.
- Choices: **Allow once** / **Allow for session** / **Deny** /
  **Deny for session**. "For session" answers append an in-memory rule at the
  *front* of the rule list (first-match-wins makes the grant/refusal sticky
  for exactly matching calls).
- Remote relay: works unchanged (ask_user signals already support remote
  answers); the timeout that the signal path already applies resolves to
  deny, fail closed.
- No "always allow, persist" choice in the ask prompt itself. Durable rules
  are written by the human editing config or via an explicit
  `/permissions` command — a one-keystroke path from "the agent wants X" to
  "X is allowed forever" is how users train themselves to grant everything.

### Ask modes (session-only, set by `/permissions`, cleared on session switch)

- **Timeout**: `ask_timeout_s <= 0` = no deadline. `/permissions timeout <s|off|default>`
  overrides for the session. Every prompt also offers **Wait (no timeout)**:
  re-asks the same call with no deadline (contextvar, that prompt only).
  `security.permissions.ask_timeout()` is the one source for the engine and
  every UI countdown.
- **Allow program for session: `<argv0>`** (run_argv/run_argv_bg): session rule
  `re:^<argv0>(\s|$)`. For dynamic commands (`python -c '<new code>'`) where
  the exact-match grant never repeats. `bash`/`python` = effectively everything.
- **Auto (classifier decides)**: offered when a classifier endpoint is usable
  (`classify.check_endpoint`, any `classify.mode`). Allows only label `safe`
  with confidence ≥ `classify.review_below_confidence`; anything else or
  classifier down = deny. A call too long for the classifier to read in full is
  never auto-approved. `/permissions auto on`: classifier answers first for
  every ask; non-safe/unavailable falls through to the human prompt.
- **Approve-all** (`/permissions yolo`): every `ask` and every
  `confirm_action` tripwire → allow, logged at WARNING. `deny` rules and all
  enforcement layers still apply. Requires `[permissions] allow_approve_all =
  true` from a non-project config layer (project layer ignored with warning),
  then two-phase: `/permissions yolo` prints a random code, `/permissions yolo
  <code>` within 60s arms it; a wrong code burns the pending confirmation.
  `/permissions yolo off` disarms. Intended for harness/sandbox testing.
- HTTP UI and sidecar: parallel tool calls can have several prompts open. Each
  `permission` event carries an `id`; `POST /api/permission` needs `{id, choice}`
  and refuses an id that is no longer waiting. `/api/state` lists open prompts
  under `permissions` (`ui/permission_requests.py`).
- HTTP UI: an answered prompt box is removed and replaced by a one-line record
  in the turn's work fold (same for loop-guard prompts).

## Persistence

- **Session grants**: in-memory only, front of the rule list, die with the
  process. Never written to disk.
- **Durable rules**: two sources, merged in this order (later = higher
  precedence at the front of the list):
  1. `[permissions]` in the normal config layers (user/device/local/project
     TOML) — ordinary config, subject to the existing layer merge.
  2. `.agent/permissions.json` — rules added via `/permissions` at runtime.
- `.agent/permissions.json` **must be in the built-in `write_deny_globs`**
  (same treatment as `path_grants.json`, which already established the
  pattern and the reason: the agent's own file tools must not be able to
  edit the policy that constrains them — otherwise a prompt-injected agent
  rewrites its own permissions and every rule is theater).
- Project-layer TOML `[permissions]` rules from a *cloned repo* are
  untrusted input. v1 keeps it simple and safe: project-layer rules may only
  contain `deny`/`ask` verdicts; an `allow` rule in the project layer is
  ignored with a warning (a hostile repo may restrict the agent, never
  loosen it). Revisit alongside S4's content-hash approval mechanism if
  project-level allows turn out to be wanted.

## Failure modes

- Malformed rule (bad glob, `re:` that doesn't compile, `match` on a tool
  with no primary arg): config-load error, session refuses to start. Policy
  must not degrade silently.
- Permission engine internal error at call time: resolve to `ask` if
  interactive, `deny` otherwise. Never fail open.
- `.agent/permissions.json` unreadable/corrupt: warn + ignore the file
  (config-layer rules still apply); do not fail open by skipping the whole
  engine.

## Implementation sketch (PLAN_NORMAL hand-off)

1. `config/models.py`: `PermissionRule` + `PermissionsConfig` dataclasses;
   loader wiring + load-time validation (glob/regex compile, primary-arg
   check, project-layer allow-stripping). ~Tests: load/validate matrix.
2. `security/permissions.py`: `evaluate(tool_name, args) -> Verdict` with
   the rule walk, session-grant list, `PERMISSION_MATCH_ARG` table, and the
   `_internal_security` bypass. Pure function + tiny state object; the bulk
   of the test surface lives here, offline.
3. `core/tool_calls.py`: invoke `evaluate()` in `execute_tool()` *after* the
   existing mode gates, before hooks/pre_tool. Deny → structured error;
   ask → existing ask_user signal, map answer to verdict + session grant.
4. `.agent/permissions.json` read/write + `write_deny_globs` addition +
   `/permissions` command (list rules, add durable rule, drop session
   grants). Follow `path_grants.py` persistence idioms.
5. Call-order tests for the narrowing invariant (ultrasecure, air-gap,
   deny-globs) and the ask-timeout→deny path.

Each step is mechanically verifiable; none requires judgment beyond this
document.
