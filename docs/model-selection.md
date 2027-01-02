# Simple model selection — `/use`

Three plain knobs on top of precise ones. `core/simple_select.py`.

| knob | values | writes | precise control |
|---|---|---|---|
| where | auto · local · cloud | `agent.model_mode`: auto = mode before first `/use` (config/startup profile), local = `private` (this machine + own LAN), cloud = `cloud` (third-party only) | `/mode` |
| model | auto · fast · balanced · strong | auto_tier ladder `effort`: smart (per prompt) · quick (weakest) · balanced (middle) · deep (strongest); enables ladder, releases `/model` pin | `/effort`, `/model` |
| effort | off · low · medium · high · xhigh | `llm.think_level`: off · low · normal · high · max | `/think` |

- `/use cloud strong xhigh`, `/use fast`, `/use auto`, `/use effort=high`. Disjoint tokens → any order/subset. Aliases: lan/private→local, quick→fast, deep→strong, max→xhigh.
- No-cloud modes (`private`, `lan-only`, `local-only`): startup/role pool walks may fall back between own endpoints, never onto cloud entries — all own endpoints down → role unresolved + warning, not a silent third-party session. Explicit `/model` pin still honored.
- Ladder ranks live entries allowed by current mode → `where` and `model` compose ("local strong" = strongest LAN/local box).
- View derived from knobs: state it cannot name shows `custom` with raw value (e.g. `lan-only · 📌glm · high` after `/mode lan-only` + `/model glm`).
- HTTP UI: header chip `where · model · effort ▾` → popover, one row per knob, "advanced…" opens models panel. API: `POST /api/model {"action":"simple", where?, model?, effort?}`; state in `/api/state.simple`, SSE `simple`.
- Session-only, like the knobs underneath. Persist via `agent.model_mode`, `auto_tier.{enabled,ladder,effort}`, `llm.think_level`.
- Good ladder needs `params_b` or `*_index` on entries (`model_power`).

# Own model-modes — `agent.model_modes`

`config/registry.py` `CustomMode`. User layer only.

```yaml
agent:
  model_mode: own-plus
  model_modes:
    own-plus: {base: private, allow: [some-cloud-entry]}
```

- Allows all the base allows + exactly the named `[models]` entries. Matched by entry name: another entry or provider with the same model stays out.
- `base: private` = this machine + own LAN. That alone is the built-in `private` mode.
- Named entries come last: pools, `/mode` re-pin, role candidates, decision-maker, failover (`failover_to_named`, after every own endpoint). Never target of idle offload. Auto-tier ladder ranks them by power like any other entry.
- Mistakes warn and never widen: unknown base or mode name → `private` without the entries; unknown entry → ignored; name of a built-in mode → only what both allow; entry changed by a project config → not allowed.
- `/mode own-plus`, `AGENT_MODEL_MODE`, header dropdown, startup profile check (keeps it). `--private` sessions stay local only.

# What the mode binds

- `spawn_agents`: explicit `model`, `kind`, `[parallel].workers`, decision-maker, spill. Refusal = error for that task naming `/mode`; `/models disable` counts too.
- No-cloud mode (`private`, `lan-only`, `local-only`, own mode on such a base): failover, escalation, `[explore].model`, role `internet`, `review_changes`, all background roles. A cloud pin there counts as unset → session's model.
- Not bound: the session's own pinned model, embeddings, `[tool_compaction].base_url`, `[classify]`.

- Project config: may only narrow the mode (else ignored with a warning). Cannot call a cloud endpoint local; under a no-cloud mode cannot move a known entry to the cloud or pin a role there. `[tool_compaction].base_url` is user-only.
- Startup profile check never leaves a no-cloud mode for a wider one unless the user types it.

# Recommendations by kind of task — `[recommendations]`

`config/recommendations.py` (loader), `tools/parallel/kinds.py` (use), `/models recommend [kind]` (view).

- `file`: JSON, schema 1, absolute path or `~`. Keys used: `default`, `updated`, `models.<id>.{owncoder_entry,npu_percent,worker_timeout_s}`, `tasks.<kind>.{title,pick,avoid,limits,input}`, `pick[].{model,settings,why,confidence}`. Bad file → one log warning, feature off.
- Kind offered as `spawn_agents` task field `kind` when its first pick is not `default`, has an entry with that model id, is not `untested`, input is text. List built at start; picks read at each call.
- Precedence: `model` > `kind` > decision-maker. Applied whole or not at all; result carries `recommendation: {kind, applied, reason?}`.
- Not applied: entry disabled, outside the mode, embedder, unavailable; cloud or paid while the session's model is not; would unload the session's model (same `base_url`, `npu_percent` sum > 100 or unknown, `allow_swap: false`); unknown setting; think level changed in the session.
- Settings: `max_tokens`, `reasoning_effort`, `enable_thinking: false`.
- Other tasks of the call leave that device alone; models on one endpoint run one after the other.

# Per-entry reasoning effort and time limit

- `[models.X].reasoning_effort`: sent as given instead of the configured `think_level`, without its hint. `/think` with a level other than the configured one wins.
- `[models.X].worker_timeout_s`: worker limit = max(`[parallel].worker_timeout_seconds`, entry, recommendation). Lane wait not counted; waiting for a `[concurrency]` GPU slot or in the server's queue is. HTTP read timeout is raised to match.
- Worker result has `ran_on` when failover or the ladder replaced the chosen entry.
