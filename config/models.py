"""Configuration dataclasses for local-code-agent."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class LLMConfig:
    """Global LLM settings and safety fuses."""
    base_url: str = "http://localhost:8080/v1"
    api_key: str = "local"
    model: str = "qwen3-coder-30b"
    ctx_window: int = 0           # 0 = auto (filled by probe); set explicitly to cap usage
    global_max_ctx: int = 0       # hard ceiling applied after probe (0 = no global cap)
    auto_detect_ctx: bool = True  # query server for actual context size on startup
    compaction_threshold: float = 0.75
    compaction_message_threshold: int = 0
    # Share of the compaction token budget kept verbatim as the recent tail
    # (also at most a third of the message cap). A tool-heavy model fills the
    # fixed 4-turn tail with 8 tiny messages, so compaction left it 5-9
    # messages and wiped its working memory every few rounds. 0 = fixed tail.
    compaction_tail_fraction: float = 0.25
    # Hold a due compaction back while the endpoint's prompt cache is still warm
    # and intact (core/prompt_cache.py defer_for_cache). Compaction rewrites the
    # message prefix, so doing it while the cache is live throws that cache away
    # and the next request re-pays full price for the whole prompt; waiting for
    # the cache to expire makes the same compaction free. Off by default — it
    # trades context headroom for money, and only providers that discount cached
    # input tokens benefit. Needs cache_ttl > 0. Note this pulls the opposite way
    # from the health-reactive budget in core/context_budget.py.
    defer_compaction_for_cache: bool = False
    max_output_tokens: int = 4096
    max_iterations: int | None = None  # cap on tool-call rounds per user turn (None/0 = unlimited)
    goal: str | None = None            # completion condition; prefix "$" for shell check
    goal_max_iterations: int = 200     # hard ceiling when goal is set
    temperature: float = 0.7
    seed: int | None = None
    # Send images inline to this endpoint. "auto" = decide from the model id
    # (core/vision.hints_vision); "on"/"off" force it. A wrong "on" is a hard
    # 400 from the backend, so auto never guesses yes without a hint.
    vision: str = "auto"          # auto | on | off
    think_level: str = "normal"
    think_budget: int = -1          # token budget for thinking; -1 = unlimited / server default
    reasoning_effort: str = ""      # from the active entry (see ModelEntry); "" = by think_level
    narration_fallback: bool = True
    # Send `tool_choice: "required"` when the endpoint is probed as honouring it
    # without dropping content (agent.config.model_probe.tool_choice_support).
    # "off" is the default until it is measured: required makes a hallucinated
    # call unreachable at sampling time, but on a weaker model it can also
    # produce spurious calls — a pointless read_file emitted only to satisfy the
    # constraint — which trades the nudge loop for tool spam. It also zeroes
    # confidence.schema_error_share, which the auto-tier gate reads to avoid
    # escalating on format failures.
    tool_choice_required: str = "off"   # off | auto (auto = use it where probed safe)
    cache_ttl: int = 300         # prompt cache TTL in seconds; 0 = disable cache tracking
    # Explicit prompt-cache breakpoints. "off" suits every endpoint that caches
    # prefixes automatically (OpenAI, DeepSeek, vLLM, llama.cpp) and is the only
    # safe default: an endpoint that validates its request schema rejects the
    # markers outright. "anthropic" emits cache_control blocks.
    cache_breakpoints: str = "off"   # off | anthropic
    gpu: bool = False             # True when resolved default entry is in [concurrency].gpu_pool
    # Mirrors ModelEntry.assume_available for the resolved default entry, so a
    # status probe judges the active model the same way routing does.
    assume_available: bool = False
    request_timeout: int = 600    # hard ceiling (s) for a single LLM request; 0 = SDK default
    stream_stall_seconds: int = 90  # mid-stream gap (after first token) before declaring a wedge (0 = off)
    stream_ttft_seconds: int = 600  # wait for FIRST token before declaring a wedge; prefill on a big
    #                                 prompt emits no chunks, so this must exceed worst-case prefill (0 = off)
    stream_heartbeat_seconds: int = 20  # while waiting on a quiet stream, emit a progress heartbeat this
    #                                     often so a slow-but-alive backend never looks frozen (0 = off)
    stream_ttft_adaptive: bool = True  # derive the first-token fuse from this model's measured
    #                                    prefill history scaled to the prompt size (metrics/ttft_expect.py);
    #                                    falls back to stream_ttft_seconds until ~8 samples exist
    stream_stall_retries: int = 1   # retries after a stall/timeout before giving up
    rate_limit_retries: int = 3   # backoff-retries on HTTP 429 per turn before failover/surfacing
    transport_retries: int = 1    # same-request retries on a dropped socket / request timeout before
    #                               the endpoint is written off (cooldown + failover); 0 = mark it down
    #                               on the first transport error. The SDK's own retries are disabled
    #                               (llm_client max_retries=0), so this is what replaces them.


@dataclass
class EmbeddingsConfig:
    base_url: str = "http://localhost:8080/v1"
    model: str = "nomic-embed-text"
    dimensions: int = 768
    max_tokens: int = 512  # truncate input to this many tokens before embedding (0 = no limit)
    embed_workers: int = 1  # concurrent embed requests; 1 = serial (safe for local models)
    timeout_s: float = 15.0  # per-request timeout; a hung endpoint must not stall turns
    # Asymmetric-model support. Qwen3-Embedding expects a task instruction on
    # the QUERY side only ("Instruct: <task>\nQuery: <text>"); documents are
    # embedded bare. Empty = symmetric, which is correct for bge-m3 and every
    # other BERT-style encoder — setting it for those HURTS retrieval.
    query_instruct: str = ""


@dataclass
class RAGConfig:
    db_path: str = ".agent/index.db"
    archive_db_path: str = ".agent/index-archive.db"
    archive_ttl_days: int = 14   # 0 disables expiration (archive kept forever)
    chunk_min_tokens: int = 20
    chunk_max_tokens: int = 400
    top_k: int = 8
    hybrid: bool = True
    # Also index generic text files (.md, .toml, .example, .template, Makefile,
    # any unknown extension that sniffs as text). Code extensions are unaffected.
    index_text_files: bool = True
    # Local embeddings server launcher (agent/rag/embed_server.py — `agent
    # embed --start`). Points at an external sub-project script that starts an
    # OpenAI-compatible embeddings server on config.embeddings.base_url; the
    # script receives one argument: "cpu" or "gpu". "" disables the launcher.
    embed_server_command: str = ""
    embed_server_device: str = "cpu"  # default when --gpu/--cpu not given
    # Startup behaviour when no embeddings endpoint answers (config/profile_detect.py):
    #   "ask" — prompt for cpu/gpu/no on an interactive tty (default)
    #   "cpu" / "gpu" — start on that device without asking
    #   "off" — never start, just warn
    # Needs embed_server_command; without it the check only prints how to set it.
    embed_server_autostart: str = "ask"
    # Temporary extra launcher instances for a full re-embed (`agent index
    # --reembed`, startup mismatch prompt): "gpu0", "gpu1", "gpu", "cpu". Each
    # gets a free port (EMB_PORT) and, for gpuN, EMB_GPU=N; all are stopped
    # when the run ends. Empty = configured endpoint only.
    reembed_helpers: list = field(default_factory=list)
    # Per-file byte cap for generic text files (binary-sniffed; code files exempt).
    text_max_bytes: int = 256 * 1024
    # Background index maintenance (agent/rag/maintainer.py): incremental passes
    # shortly after files change, only while the agent is idle and the host is not
    # loaded. Never runs the LLM summarizer — it only queues changed units.
    auto_index: bool = True
    auto_index_idle_seconds: float = 15.0   # quiet time after a turn before a pass
    auto_index_poll_seconds: float = 120.0  # safety-net rescan when no change event arrives
    auto_index_max_load: float = 0.5        # skip while 1-min loadavg > this x CPU count
    # A localhost embeddings server is assumed to be the CPU launcher
    # (embed_server_device) — sustained CPU embeddings can freeze the host.
    auto_index_allow_local_embed: bool = False
    # Keep the per-project KB in step with the code: after an index pass, refresh
    # graphify-out/graph.json when sources are newer (graphify update, niced) and
    # re-import it with trusted summaries. At most once per interval.
    auto_kb: bool = True
    auto_kb_min_interval_seconds: float = 300.0
    # Drain the summary queue a little per idle pass, most-used files first.
    # Only summarizer-pool endpoints on localhost or a private LAN are used —
    # code is never sent to a cloud model from the background.
    auto_describe: bool = True
    auto_describe_max_units: int = 20
    auto_describe_max_seconds: float = 120.0


@dataclass
class AsmAnalysisConfig:
    enabled: bool = False
    splitter_ctx_tokens: int = 8192
    splitter_overlap_lines: int = 20
    describer_model: str = ""          # empty = inherit llm.model
    describer_ctx_tokens: int = 8192
    group_size: int = 8
    max_levels: int = 6
    rea_server: str = "rea"            # MCP server name analyze_binary reads facts from


@dataclass
class SummarizationConfig:
    enabled: bool = True
    db_path: str = ".agent/summaries.db"
    describer_model: str = ""      # empty = inherit llm.model
    ctx_tokens: int = 4096
    max_output_tokens: int = 256
    group_size: int = 10
    max_levels: int = 3
    # One roll-up unit per file over its top-level units: a file summary and a
    # navigable file → parts tree. Costs one extra LLM call per changed file.
    file_rollups: bool = False


@dataclass
class RevisionsConfig:
    """``expect_rev`` compare-and-swap on the mutating file tools.

    See agent/core/revisions.py. ``mode`` is staged because turning this on hard
    breaks every prompt that does not know about the argument yet:

        off      the argument is ignored
        warn     a missing pin is fine; a *wrong* pin still refuses the write
        require  every mutating call must carry a pin

    ``handles`` mints short ids (``r7``) alongside the sha at read time, for
    models that carry three tokens more reliably than sixty-four hex characters.
    """
    mode: str = "off"        # "off" | "warn" | "require"
    handles: bool = True


@dataclass
class ToolsConfig:
    allow_shell: bool = True
    shell_timeout: int = 30
    working_dir: str = "."
    agent_dir: str = ".agent"
    preamble_path: str = ".agent/agent.preamble"
    search_parents: bool = True
    refactor_hint_min_lines: int = 400   # file must be at least this many lines
    refactor_hint_min_edits: int = 4     # agent must have edited it at least this many times
    # After this many unbounded reads of ONE file in a session, read_file stops
    # serving content for it and returns only the outline: a model paging a file
    # this often is hunting for a symbol, which find_symbol/grep_code answer in
    # one call. 0 disables the wall (hints alone still fire).
    outline_only_after_reads: int = 0
    # Unbounded read_file: a file within BOTH limits is served whole. Lines alone
    # say nothing about size (a minified bundle is 3 lines and megabytes), so
    # characters are capped too; tokens are unknown at this point.
    read_full_max_lines: int = 200
    read_full_max_chars: int = 12_000
    # Bigger files are still served whole while the context is mostly empty:
    # estimated tokens <= headroom * fraction, up to hard_max_chars. Lets a small
    # project or a surgical change read each file once instead of in ranges that
    # add up to more than the file. 0 disables.
    read_full_headroom_fraction: float = 0.25
    read_full_hard_max_chars: int = 100_000
    # Ranged read_file (start_line/end_line) is capped too: a one-line range of
    # a minified bundle is still megabytes. The cut note says how to continue.
    read_range_max_chars: int = 16_000
    # What edit_file sends back after an edit of a file that read_file would serve
    # whole: "region" = the changed lines with context, or the "whole" file. A bigger
    # file always gets the region. A model entry's edit_view overrides this.
    edit_view: str = "region"
    # Stage-scoped reads: when compaction is due, read_file results the task has
    # moved past (file changed since, superseded by a later read, or untouched
    # for release_idle_calls tool calls) become one-line stubs first. If that
    # frees enough, the LLM summary is skipped.
    release_reads: bool = True
    release_idle_calls: int = 12
    # Project snapshot at session start (core/preload.py):
    #   off  — nothing;  map — file list + landmarks;  full — every text file;
    #   auto — full when the project fits all limits below, else map.
    # "full" still falls back to map when a limit is exceeded. Dropped at compaction.
    preload_mode: str = "auto"
    preload_max_chars: int = 40_000
    preload_window_fraction: float = 0.15   # estimated tokens <= window * fraction
    preload_min_window: int = 32_000        # smaller windows get the map only
    preload_map_max_files: int = 300        # more files → no preload at all
    revisions: RevisionsConfig = field(default_factory=RevisionsConfig)


@dataclass
class ThemeConfig:
    """Color theme for both the Textual TUI and the simple terminal loop.

    All colors are hex strings (#RRGGBB).  Override any of these under
    [ui.theme] in agent.toml to create your own theme.  Example:

        [ui.theme]
        active     = "#00BFFF"   # sky-blue accent instead of orange
        chat_bg    = "#0A1420"   # navy chat area instead of near-black
    """
    # ── Backgrounds ────────────────────────────────────────────────────────
    bg:            str = "#0C0C0C"   # main screen background
    panel_bg:      str = "#141414"   # header / status-bar background
    panel_bg_dark: str = "#0E0E0E"   # slightly darker panel (git bar)
    chat_bg:       str = "#111111"   # log/chat area unfocused background
    chat_bg_focus: str = "#191919"   # log/chat area focused background
    input_bg:      str = "#111111"   # input box unfocused background
    input_bg_focus: str = "#191919"  # input box focused background

    # ── Accent ─────────────────────────────────────────────────────────────
    active: str = "#E8801A"   # active / emphasized element color (orange)

    # ── Scrollbars ─────────────────────────────────────────────────────────
    scrollbar_bg:    str = "#1C1C1C"   # scrollbar track
    scrollbar_thumb: str = "#3A3A3A"   # scrollbar handle

    # ── Text ───────────────────────────────────────────────────────────────
    text:     str = "#C0C0C0"   # normal text
    text_dim: str = "#505050"   # de-emphasised text

    # ── Semantic roles ─────────────────────────────────────────────────────
    user_color:   str = "#388E3C"   # "You:" label  (medium green)
    agent_color:  str = "#E8801A"   # "Agent:" label (orange — emphasised)
    tool_color:   str = "#505050"   # tool-call indicator (dim)
    cmd_color:    str = "#388E3C"   # slash-command names in /help (green)
    prompt:       str = "#388E3C"   # CLI input prompt ">" (green)
    success:      str = "#388E3C"   # success messages
    warning:      str = "#F9A825"   # warning / unknown-command messages
    error:        str = "#C62828"   # error messages
    thinking_color: str = "#404060" # reasoning/thinking text color


@dataclass
class ChangesetConfig:
    """Per-round file-change summary: disclosure thresholds and how it is folded.

    The int fields mirror ``core.changeset.Limits`` — see
    :func:`agent.core.changeset.limits_from_config` for the fallback used when
    this section is absent.
    """
    enabled: bool = True
    inline_max_files: int = 3
    inline_max_lines: int = 80
    list_max_files: int = 50
    max_diff_bytes: int = 262144
    max_total_bytes: int = 4194304
    context_lines: int = 3
    fold_journal: str = "on_next_round"  # "on_next_round" | "immediately" | "never"
    session_rollup: bool = True
    prose_summary: str = "off"  # "off" | "background" | "always"


@dataclass
class UIConfig:
    mode: str = "textual"  # "textual" | "simple" | "http"
    http_host: str = "0.0.0.0"  # http mode bind address ("127.0.0.1" is private, "0.0.0.0" exposes on LAN)
    http_port: int = 8180  # http mode port; walks forward up to +19 if taken
    http_tls_cert: str = ""  # PEM cert path — enables HTTPS, required for browser microphone on a LAN IP
    http_tls_key: str = ""  # PEM private key path
    # Without cert/key: "lan" = self-signed cert (~/.config/agent/tls) when bound beyond
    # loopback, "always" = also on loopback, "off" = plain HTTP. Same port redirects http→https.
    http_tls_auto: str = "lan"
    # Unknown browsers (no startup token) may ask to connect; the operator approves in
    # the agent's terminal or an open tab. Approved browsers get their own cookie token.
    connect_approval: bool = True
    connect_remember_days: int = 30   # lifetime of a "remember" approval
    # Skip the Origin/Host allow-list: the UI answers under any IP/name that reaches the
    # port. The token / approved-browser cookie still gate every request; approval
    # prompts show the Host so a DNS-rebinding page stands out. Also --allow-any-host.
    http_allow_any_host: bool = False
    http_sidecar_host: str = "127.0.0.1"  # sidecar bind address; it serves plain HTTP, so LAN exposure is opt-in
    http_sidecar: bool = False  # run a companion browser view alongside textual/simple mode (see ui/http_sidecar.py)
    allowed_hosts: list = field(default_factory=list)  # extra Origin/Host names accepted by the HTTP UI beyond loopback (e.g. ["192.168.31.42"] for LAN access); also settable via --allow-host
    q_summaries: bool = False
    show_token_count: bool = True
    chat_wrap: str = "last used"  # 'wrap', 'nowrap', or 'last used'
    round_summary: bool = True  # show gray Q/A summary line after each turn
    reasoning_fold: str = "end_of_round"  # "immediate" | "end_of_round" | "never"
    bell_on_input_request: bool = True  # BEL when agent finishes/fails and waits for input
    terminal_title: str = "auto"  # "auto" = animated spinner+activity | "off" = no title mgmt
    terminal_title_session: str = "name"  # "name" | "id" | "both" | "off" — session info in title
    terminal_title_icon: str = "🌟"  # prefix icon, e.g. "🌟" | "🤖"
    qa_summary_mode: str = "lazy"  # "lazy" (on tab open) | "background" (after each turn) | "off"
    spinner_animation: str = "box"  # preset name or custom chars; see ui/spinner.py SPINNER_PRESETS
    show_active_models: str = "auto"  # status-bar model breakdown: "auto" (when >1 model or subagents live) | "always" | "off"
    chat_restore_expand_last: int = 3  # on resume, render last N turns in full; older turns fold to one line (0 = fold all)
    # HTTP UI folded tool-call row: which args to show, at what weight. Keys:
    # "default" + optional per-tool names. See ui/tool_summary.py, docs/tool_summary.md.
    tool_summary: dict = field(default_factory=dict)
    tilix_folds: bool = False  # emit OSC-777 fold escapes around each round (patched tilix only; simple/readline UI)
    theme: ThemeConfig = field(default_factory=ThemeConfig)
    changeset: ChangesetConfig = field(default_factory=ChangesetConfig)


@dataclass
class CompilePromptsConfig:
    """Per-(model, api) compression of static prompt files."""
    enabled: bool = True
    exclude: list = field(default_factory=list)        # prompt filenames to never compile
    auto_spawn: bool = True             # background-compile new prompts on first session load
    auto_recompile: bool = True
    max_recompile_attempts: int = 3
    error_rate_threshold: float = 0.2   # absolute floor: compiled arm must exceed this before acting
    min_samples: int = 20               # per-arm call count required before a verdict
    min_savings_ratio: float = 0.10
    holdout_ratio: float = 0.15         # fraction of sessions served the *original* as A/B control
    regression_margin: float = 0.10     # compiled must be ≥ this much worse than control to act
    cache_dir: str = ".agent/compiled_prompts"


@dataclass
class LoopGuardConfig:
    """Deterministic loop detector for the tool-call dispatch loop."""
    enabled: bool = True
    window: int = 10
    repeat_threshold: int = 3
    per_tool_threshold: dict = field(default_factory=lambda: {
        "list_files": 6,
        "read_file": 5,
        "search_code": 5,
    })
    # Absolute per-turn call budget per tool name, args-independent — catches a
    # model rephrasing the same failing call so exact signatures never repeat.
    per_tool_call_cap: dict = field(default_factory=lambda: {
        "web_search": 15,
        "web_fetch": 30,
        # Generous backstop: shell is most of a weak model's traffic, and the
        # near-duplicate check below is what catches reworded repeats. For
        # shell tools the count restarts after each successful edit/write
        # (LoopDetector.note_mutation): shell calls with no edit in between.
        "run_argv": 80,
    })
    # Shell near-duplicates (same command modulo numbers/hex/quotes/spacing,
    # see core/attempt_ledger.py) within the last near_window calls. Wider than
    # `window` because a model making ~1 call per round spreads its repeats out.
    # 0 threshold disables.
    near_window: int = 40
    near_repeat_threshold: int = 5
    # Add a `purpose` arg to every tool: "on" | "off" | "auto" (after a few
    # requests in which the model showed no reasoning). Gives a reasoning-free
    # model a visible statement of intent that the attempt ledger keeps.
    purpose_scaffold: str = "auto"
    # Consecutive iterations in which EVERY tool call errored before the turn is
    # hard-stopped (0 = off). Catches dead/rate-limited backends.
    error_streak_threshold: int = 4
    # A call repeating the previous round's call with the same arguments AND the
    # same result gets an error instead of its result (MoE router re-picking the
    # same expert -> deadloop). The next request is then sampled at
    # repeat_temperature (if higher than the configured one) to shake it loose.
    identical_repeat_error: bool = True
    repeat_temperature: float = 0.6   # 0 = no temperature bump


@dataclass
class VerifyConfig:
    """Post-edit verification: run a project command before ending a turn that edited files."""
    enabled: bool = False
    command: str = ""          # e.g. ".venv/bin/pytest tests/unit -q"; empty disables
    timeout_s: int = 120
    max_attempts: int = 2      # verify-fail -> fix cycles per turn
    max_output_chars: int = 4000   # tail of failing output injected into context


@dataclass
class CheckpointsConfig:
    """Persistence for session-wide edit checkpoints (core/checkpoint.py).

    The journal holds a pre-image copy of every edited file, so it is mirrored
    to .agent/checkpoints/ with content-addressed blobs (identical pre-images
    collapse) and pruned by age at session start. Turn `persist` off to keep the
    old memory-only behavior, where a crash loses the rollback point.
    """
    persist: bool = True
    max_age_days: float = 7.0   # drop journal entries older than this (0 = keep forever)
    # Create a checkpoint automatically every N successful edits, so a rollback
    # point exists without the user having remembered to run /checkpoint new.
    # 0 disables auto-checkpointing (manual checkpoints still work).
    auto_interval: int = 5
    # Revert to the newest auto checkpoint when a turn dies with an error.
    # Off by default: rolling files back is destructive and the edits made
    # before a failure are often still wanted. When off, the turn-error note
    # names the checkpoint so the user can roll back deliberately.
    # Never fires on Ctrl-C / cancellation — that is a stop, not a failure.
    auto_rollback_on_error: bool = False


@dataclass
class DiagnosticsCheckerConfig:
    """One declared file-scoped checker (see DiagnosticsConfig).

    agent.toml example:

        [[diagnostics.checkers]]
        suffixes = [".py"]
        command = ["ruff", "check", "--output-format", "concise", "{file}"]
    """
    suffixes: list = field(default_factory=list)   # file extensions, with the dot
    command: list = field(default_factory=list)    # argv; "{file}" -> edited file path


@dataclass
class DiagnosticsConfig:
    """Per-edit, file-scoped diagnostics folded into the tool result.

    Distinct from [verify]: that runs one project-wide command at the end of a
    turn; this runs a fast single-file checker right after each successful edit,
    so the model sees the breakage on its next step. Declaring `checkers` takes
    the command as written; leaving it empty auto-selects installed checkers.
    """
    enabled: bool = False
    timeout_s: float = 5.0       # per checker, per file — must stay sub-turn
    max_findings: int = 10       # cap injected lines so a noisy file can't flood context
    checkers: list = field(default_factory=list)   # [[diagnostics.checkers]] entries


@dataclass
class TestSuiteConfig:
    """One declared test suite (see TestsConfig).

    agent.toml example:

        [[tests.suites]]
        name = "agent-unit"
        dir = "agent"                                  # relative to working_dir
        command = ".venv/bin/python -m pytest tests/unit -q"
    """
    __test__ = False  # not a test class, despite the Test* name (pytest collector)
    name: str = ""
    dir: str = "."             # cwd for the command, relative to working_dir
    command: str = ""          # shell command; carries its own interpreter/env choices
    env: dict = field(default_factory=dict)   # extra environment variables
    timeout_s: int = 0         # 0 = use the run_tests call's timeout
    default: bool = True       # included when run_tests() is called with no suite/pattern
    parser: str = "auto"       # output parser: auto|pytest|go|cargo|none


@dataclass
class TestsConfig:
    """Declared test suites for the run_tests tool.

    Declaration beats detection: a polyglot/monorepo project lists its suites
    here (each with its own dir, interpreter, env), and run_tests runs them
    as written. Projects with no suites fall back to convention detection
    (make test / just test / scripts/test.sh) and then framework heuristics.
    """
    __test__ = False  # not a test class, despite the Test* name (pytest collector)
    suites: list = field(default_factory=list)


@dataclass
class ConfidenceGuardConfig:
    """Behavioral non-convergence detector.

    Fires when tool calls consistently fail, return null, or repeat identical
    results — indicating the model is circling blind without self-awareness.
    """
    enabled: bool = True
    window: int = 8                    # sliding window of tool call results
    error_rate_threshold: float = 0.6  # trigger if >N fraction are errors
    null_rate_threshold: float = 0.6   # trigger if >N fraction are null/empty
    dup_rate_threshold: float = 0.5    # trigger if >N fraction are duplicate results
    score_threshold: float = 0.35      # composite score below which intervention fires
    inject_cooldown: int = 3           # min tool-call iters between injections


@dataclass
class LogsConfig:
    """Logging configuration."""
    level: str = "DEBUG"
    stderr_level: str = "WARNING"
    max_bytes: int = 20 * 1024 * 1024   # 20 MB per log file
    backup_count: int = 5
    dedupe_preamble: bool = True        # log system+tools once, reference by hash after
    sources: dict = field(default_factory=lambda: {
        "httpcore": "WARNING",
        "httpx": "WARNING",
        "openai._base_client": "INFO",
        "asyncio": "INFO",
        "websockets.client": "WARNING",
        "websockets.server": "WARNING",
    })


@dataclass
class TokenLimitsConfig:
    """Per-call max_tokens limits for non-chat LLM paths."""
    asm_splitter: int = 256
    asm_describer: int = 512
    asm_function: int = 1024     # analyze_binary per-function description (behaviour for rewrite)
    commit_message: int = 8192
    commit_message_max_tokens: int = 16384
    commit_message_reserved: int = 512
    commit_chunk_chars: int = 0  # chunk size for diffs that do not fit one request; 0 = 50% of ctx_window
    commit_summary_tokens: int = 1024
    prompt_compile_min: int = 2048
    compactor_analyze_min: int = 2048
    compactor_synthesize_initial: int = 2048
    compactor_synthesize_retry: int = 4096
    idle_compaction_seconds: float = 120.0  # 0 = disabled


@dataclass
class ToolCompactionConfig:
    """Per-tool-call result compaction via a small LLM call."""
    enabled: bool = False
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    max_output_tokens: int = 512
    timeout_seconds: float = 30.0
    # Below this the raw result is cheaper than the risk: a 500-char floor had
    # the compactor rewriting 12-line command outputs into one-line verdicts.
    min_length_to_compact: int = 2000
    skip_on_error: bool = True
    skip_on_truncated: bool = True
    # Tools whose raw output is always passed through unchanged (never compacted).
    # read_file is exempt by default: anchor matching requires verbatim content.
    # edit_file/write_file likewise: their `current` view and syntax verdict are
    # the only post-edit copy of the file in context, and the loop guards parse
    # the result as JSON. A compactor model summarised a broken edit as "Added
    # cache subcommand to cli.py." and the agent never saw the bad indentation.
    skip_tools: list = field(default_factory=lambda: ["read_file", "edit_file", "write_file"])
    concurrency_limit: int = 2
    prompt_path: str = ""


@dataclass
class ToolDiscoveryConfig:
    """Progressive tool disclosure.

    When enabled, only a small CORE set of tool schemas is sent to the model
    every turn; the rest are advertised as a compact grouped catalog in the
    system prompt and their full schemas are loaded on demand when the model
    calls `find_tools(query)`. Keeps the schema token cost flat as the tool
    count grows, while the model stays aware that the other tools exist and
    when to reach for them.
    """
    enabled: bool = False
    # Extra tool names to always expose with full schema (added to the built-in
    # core set). Use for tools a given project leans on every turn.
    extra_core: list = field(default_factory=list)
    # Max matches returned/activated per find_tools call.
    max_results: int = 8


@dataclass
class SecurityConfig:
    """Sandbox + filesystem confinement for tool calls."""
    sandbox_backend: str = "auto"
    require_sandbox: bool = True
    # Refuse commands when the bwrap syscall filter cannot be built (libseccomp
    # missing). False = run in bwrap without it. No effect with
    # require_sandbox = false, or on firejail, which has its own filter.
    require_seccomp: bool = True
    network: str = "off"
    # How network="on" is given to a bwrap command (security/runner.py):
    #   "netns" — own network namespace via pasta (passt): the internet and
    #             LAN work, the host's loopback services, its own LAN-IP
    #             listeners and abstract sockets (X11) do not; DNS is forwarded
    #             to the host resolver. No pasta → network commands are refused
    #             with an explanation; hooks and checks run offline.
    #   "auto"  — as netns, but no pasta → host network + a one-time warning.
    #   "host"  — share the host network namespace (pre-2026-11 behaviour).
    network_isolation: str = "netns"
    cpu_seconds: int = 20
    wall_seconds: int = 30
    # Heap cap per sandboxed process (RLIMIT_DATA). 512 MB is under what a V8
    # runtime needs to start at all, so node/npx could never run; 1 GB runs
    # node and still refuses a 2 GB allocation.
    rss_mb: int = 1024
    nproc: int = 64
    fsize_mb: int = 256
    nofile: int = 256
    follow_symlinks: bool = False
    # Prepend <root>/.venv/bin (or venv/bin) to PATH for sandboxed commands, so
    # `python3`/`pip` mean the project's interpreter. The sandbox mounts only
    # /usr and the project root, so a venv outside the project is invisible and
    # bare `python3` would otherwise be the system one, without the project's
    # dependencies. See security/policy.py::_add_project_venv.
    project_venv_on_path: bool = True
    # Bind the project scratch (<agent_dir>/tmp) over /tmp inside the sandbox,
    # so a command that hardcodes /tmp writes where the next command — and the
    # file tools — can still find it. Off => /tmp stays a per-command tmpfs and
    # only $TMPDIR/$AGENT_TMP point at the scratch.
    scratch_bind_tmp: bool = True
    # Refuse to start when a protected path is missing and cannot be created.
    # The sandbox enforces the write-deny set with read-only binds, and a bind
    # needs a mountpoint: a path that does not exist yet is writable by any
    # command the agent runs, and is read back as real state at the next
    # startup (grants, compiled prompts, the sqlite stores). See
    # security/preflight.py. False downgrades the refusal to a warning.
    require_protected_paths: bool = True
    # Bind <agent_dir> read-only inside the sandbox as a single mount (the
    # scratch is re-bound read-write on top). Per-file binds cannot cover a
    # file that does not exist yet — a `-wal`/`-shm` sidecar between sqlite
    # sessions, a sealed `.enc`, a state file added in a later version — and a
    # read-only *directory* covers those too. The host process is unaffected:
    # the mount exists only inside the sandbox.
    agent_dir_read_only: bool = True
    # Ceiling for runtime path grants: a list of {"path", "mode"} entries the
    # user pre-approves in the *user* config layer (~/.config/agent/… —
    # invisible to the sandbox, unreachable for the file tools). Every grant
    # added at runtime — Access panel, /paths, an agent request — must lie
    # under one of these entries and may not raise the mode: an `ro` entry can
    # never become a `rw` grant. A project config may not set this at all (see
    # loader._clamp_project_security), so a hostile repo cannot widen its own
    # access. Empty (the default) means the project root is the whole ceiling:
    # nothing outside the tree the agent was started in can be granted until
    # the user pre-approves somewhere. An entry naming a path *exactly* also
    # raises the built-in rules in security/path_policy.py for that one path
    # (a specific key file, a specific device); an entry covering a parent
    # never does. See security/path_grants.py::_ceiling_refusal.
    grant_ceiling: list = field(default_factory=list)
    env_allow: list = field(default_factory=lambda: [
        "PATH", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "HOME",
        "USER", "LOGNAME", "TMPDIR", "PWD", "SHELL",
        "PYTHONPATH", "VIRTUAL_ENV", "PYTHONDONTWRITEBYTECODE",
        "CARGO_HOME", "RUSTUP_HOME", "GOPATH", "GOCACHE", "GOMODCACHE",
        "NODE_PATH", "npm_config_cache",
    ])
    env_deny_patterns: list = field(default_factory=lambda: [
        r".*_TOKEN$", r".*_KEY$", r".*_SECRET$", r".*_PASSWORD$",
        r"^AWS_.*", r"^GITHUB_.*", r"^GH_.*", r"^SSH_.*", r"^GPG_.*",
        r"^ANTHROPIC_.*", r"^OPENAI_.*", r"^GOOGLE_.*",
        r"^AZURE_.*", r"^GCP_.*", r"^GCLOUD_.*", r"^CLAUDE_.*",
        r"^NPM_TOKEN.*", r".*CREDENTIAL.*", r".*PASSWD.*",
        r"^DATABASE_URL$", r"^REDIS_URL$", r"^MONGO.*URI$",
        # Code-injection hooks: LD_PRELOAD loads a library into every child,
        # PYTHONSTARTUP/INSPECT/BREAKPOINT run code in every interpreter.
        # (LD_LIBRARY_PATH stays: ROCm/CUDA toolchains need it to find libs.)
        r"^LD_PRELOAD$", r"^PYTHONSTARTUP$",
        r"^PYTHONINSPECT$", r"^PYTHONBREAKPOINT$",
        # Desktop session handles: with network on, X11 is keystroke injection
        # and the session bus reaches every desktop service.
        r"^DISPLAY$", r"^WAYLAND_DISPLAY$", r"^XAUTHORITY$",
        r"^DBUS_SESSION_BUS_ADDRESS$",
    ])
    argv_allow: list = field(default_factory=list)
    # Write-deny globs (root-relative). None = use built-in defaults.
    # Set to [] to disable entirely (opt-out for trusted dev environments).
    # The per-command walk that masks secret files and binds policy files
    # read-only inside the sandbox runs before every command, so it is bounded
    # by wall time and by match count (each match is a bwrap bind; bubblewrap
    # takes at most 9000 arguments, so the match limit is clamped to 2900).
    # File count is not a limit. Past either bound the walk is incomplete and
    # part of the tree is left unprotected: the default is to refuse the
    # command rather than run it under a protection that silently lapsed. Set
    # mask_scan_fail_open to accept the gap and keep running. Read on every
    # command, so a runtime change applies to the next one. See
    # security/mask_scan.py and security/runner.py::_truncated; /sandbox shows
    # the limits and what the last scan cost.
    mask_scan_timeout_s: float = 10.0
    mask_scan_max_matches: int = 2000
    mask_scan_fail_open: bool = False
    write_deny_globs: list | None = None
    # Read-deny globs for secret files. None = use built-in defaults.
    read_deny_globs: list | None = None
    # Mask secrets (API keys, tokens, private keys, credential env-assignments)
    # in tool output before it enters the LLM context. Defence-in-depth: the
    # sandbox blocks reading secret files, this catches secrets that leak via
    # command stdout, env dumps, diffs, or non-protected files.
    redact_tool_output: bool = True
    # Air-gap mode: fail-closed against all NON-LOCAL network egress. The local
    # LLM endpoint (localhost) keeps working; web search, MCP http transports,
    # and remote notify relay channels are disabled. Best-effort at the feature
    # layer (not a kernel firewall) — see docs/MYTHOS_security_suite.md #13.
    airgap: bool = False
    # Scan output of UNTRUSTED tools (MCP servers, web fetch) for prompt-injection
    # attempts and prepend a "this is data, not instructions" banner before it
    # enters context. MCP servers (unless jailed via mcp sandbox) run outside the
    # sandbox, so their output is the likeliest injection vector. See docs/MYTHOS_security_suite.md #12.
    guard_tool_injection: bool = True
    # `/security review deep` (hot-explore + cold-judge): how many high-temperature
    # generation passes per window, and the base temperature. More passes = higher
    # recall (more creative candidates) at proportional cost; the cold judge filters.
    review_hot_samples: int = 5
    review_hot_temp: float = 0.8


@dataclass
class PermissionRule:
    """One permission rule (see PermissionsConfig / docs/permissions-design.md).

        [[permissions.rules]]
        tool    = "run_argv"        # fnmatch glob on the tool name (required)
        match   = "git push*"       # optional; matched against the tool's primary arg
        verdict = "ask"             # allow | ask | deny
        reason  = "pushes publish"  # optional; shown in the ask prompt / deny error
    """
    tool: str = ""
    match: str = ""
    verdict: str = "ask"
    reason: str = ""
    # Where the rule came from: "config" | "project" | "file" | "session".
    # Set by the loader / runtime, never by the user — it drives the
    # can-only-narrow treatment of project-layer rules.
    origin: str = "config"


@dataclass
class PermissionsConfig:
    """Interactive per-tool permissioning: allow / ask / deny with arg matching.

    A *policy* layer above the enforcement layers (sandbox, fs gate, deny globs,
    air-gap). Rules can only narrow what those already allow — an `allow` verdict
    means "no additional restriction", never "re-enable something a lower layer
    blocked". Rules are evaluated in order, first match wins; `default` applies
    when nothing matches. See docs/permissions-design.md.
    """
    default: str = "allow"      # allow | ask | deny — "allow" keeps today's behavior
    rules: list = field(default_factory=list)   # [[permissions.rules]] entries
    # Seconds to wait for an answer to an ask prompt before failing closed (deny).
    # 0 (or negative) = wait forever. Session override: /permissions timeout.
    ask_timeout_s: float = 300.0
    # Permit `/permissions yolo` (auto-approve every ask for this session, after a
    # two-phase confirmation). For harness/sandbox testing only. User-layer only:
    # a project config cannot set it.
    allow_approve_all: bool = False
    # Append security.permissions.builtin_rules() at the LOWEST precedence: a
    # short `ask` list covering actions that cannot be undone or that leave this
    # machine (force-push, remote branch deletion, publish, raw egress, sudo,
    # scheduled work). Your own rules are evaluated first and override it.
    #
    # On by default because `rules = []` with `default = "allow"` meant this
    # layer existed as a mechanism with no content: nothing was ever asked.
    # Set false to opt out entirely; a project config may only turn it on.
    builtin_rules: bool = True


@dataclass
class CredPoolConfig:
    """Credential pool for authenticated, well-behaved internet access.

    Accounts (one real free account per service) are held in an encrypted vault
    below the LLM; the session cookie is attached at the HTTP transport layer so
    a prompt-injectable internet subagent never sees credentials. Off by default.
    Accounts are added via the /credpool slash command, never in this config,
    so plaintext secrets never live in agent.toml. See docs/credential-pool.md.
    """
    enabled: bool = False
    cooldown_seconds: int = 3600   # how long to rest an account after a soft block


@dataclass
class PlanningConfig:
    """Plan-driven execution cycle."""
    enabled: bool = True
    full_instructions: bool = False     # True = inject full planning guide; False = stub only (saves ~400 tokens)
    increments_enabled: bool = False
    max_step_retries: int = 3
    squash_snap_on_success: bool = False


@dataclass
class RecoveryConfig:
    """Crash-recovery behaviour."""
    prompt_mode: str = "ask"
    enabled: bool = True


@dataclass
class ParallelConfig:
    """Parallel agent fan-out via spawn_agents tool.

    Model groups let you apply per-group concurrency limits so GPU workers
    (limit 1) don't compete with cloud workers (limit 5) under a single cap.

    agent.toml example:

        [parallel]
        enabled = true
        worker_tools = "readonly"
        worker_timeout_seconds = 600

        [parallel.groups.gpu]
        models = ["local-coder"]
        max_concurrent = 1

        [parallel.groups.cpu]
        models = ["local-fast"]
        max_concurrent = 2

        [parallel.groups.cloud]
        models = ["deepseek-r1", "deepseek-v4-preview"]
        max_concurrent = 5

    spawn_agents tasks pick a model by name; the group that owns that model
    enforces its own semaphore.  Models not in any group use global_max_concurrent.
    Tasks without a model spill onto the next live group in default-pool order
    when their best group is full (tools/parallel/main.py _spill_choices).
    Backward-compat: flat `workers` list works when groups are not defined.
    """
    enabled: bool = False
    decision: "DecisionConfig" = field(default_factory=lambda: DecisionConfig())
    # Flat worker list (backward compat / simple case — no per-group limits).
    workers: list = field(default_factory=list)
    # Global concurrency cap (applies to models not covered by any group).
    global_max_concurrent: int = 4
    # Per-group config: dict of {group_name: {"models": [...], "max_concurrent": N}}.
    # Populated by loader from [parallel.groups.*] TOML sections.
    groups: dict = field(default_factory=dict)
    # "readonly" = read_file/search_code/list_files/grep/recall only.
    # "all" = full tool set minus spawn_agents.
    # "internet" = web_search/web_fetch only (for dedicated internet fetch workers).
    worker_tools: str = "readonly"
    # A worker's limit; the larger of this, its entry's worker_timeout_s and the
    # recommendation's. Waiting for a free lane does not count.
    worker_timeout_seconds: int = 600


@dataclass
class RecommendationsConfig:
    """Model recommendations by kind of task (config/recommendations.py). User
    config layer only (loader._clamp_project_recommendations)."""
    file: str = ""              # JSON file, schema 1; "" = off
    allow_swap: bool = False    # a kind may unload the session's own model


@dataclass
class ExploreConfig:
    """explore tool: one read-only worker with isolated context for codebase questions."""
    enabled: bool = True
    model: str = ""            # model entry name; empty = main llm config
    max_iterations: int = 10
    timeout_seconds: int = 180


@dataclass
class AgentConfig:
    """Agent runtime behavior (independent of model/endpoint choice)."""
    # Operating mode:
    #   "ultrasecure" — default. Dual-LLM quarantine. Internet (web_search/web_fetch) is
    #                   stripped from the main agent; it can only reach the net via
    #                   the ask_internet broker, which spawns a disposable subagent
    #                   that holds the internet tools and returns sanitized,
    #                   LLM-re-emitted {answer,sources,quotes}. Treats the
    #                   internet-facing subagent as compromised; injection in
    #                   fetched bytes is laundered through it and never reaches the
    #                   privileged agent verbatim.
    #   "fast"        — web_search/web_fetch callable directly by the agent, every
    #                   turn. Opt-in from a USER config file only (a project
    #                   agent.toml cannot set it — see loader._clamp_project_agent).
    mode: str = "ultrasecure"  # "ultrasecure" | "fast"
    # Per-turn escape hatch while mode = "ultrasecure": when True, `/fastweb`
    # arms direct web access for the NEXT user turn only, then reverts. User
    # config only, like `mode = "fast"`.
    fast_web_per_turn: bool = False
    # Which cost tiers may be used for AUTOMATIC model selection (idle/background
    # work + spawn_agents decision-maker). Does NOT override an explicitly pinned
    # [models] default — that is always honored.
    #   "local-only"  — only local models (no network egress)
    #   "free-cloud"  — only free cloud providers (Cerebras/Groq/Mistral/OpenRouter)
    #   "free-hybrid" — local + free cloud (default: offload idle work to free cloud,
    #                   keep local model free for the main thread)
    #   "paid-cloud"  — only paid cloud models (force max quality, no downgrade)
    #   "manual"      — all tiers, but NO auto free-cloud offload: only explicit
    #                   [models]/`/model role=` pins (the user's matrix) are used
    #   "any"         — local + free + paid (idle work auto-offloads to free cloud)
    model_mode: str = "any"
    # Own modes, user layer only: {name: {base: <built-in mode>, allow: [entry, …]}}
    # = what the base allows plus exactly the named entries (config/registry.py).
    model_modes: dict = field(default_factory=dict)
    # Startup profile check (config/profile_detect.py): probe all configured
    # endpoints in parallel (pure code, no LLM), report offline hosts and
    # suggest the best matching model-mode profile for this session.
    #   "ask"  — print report; in interactive chat prompt to confirm/override
    #   "auto" — print report and apply the suggestion without prompting
    #   "off"  — skip the check
    startup_profile: str = "ask"
    # Per-tier system-prompt overlays (S5). When on, an extra prompt overlay is
    # appended for the running model's cost tier — currently a weak-model
    # ("local") overlay with shorter, more imperative tool-choice discipline.
    # Default OFF: the overlay must be validated per-model against the eval
    # judge (evals/run.py --judge --baseline) before being enabled, per
    # docs/weak-model-prompt-design.md. Values: "off" | "auto" | "local".
    #   off   — never append an overlay (current behavior)
    #   auto  — append the overlay matching the default entry's tier
    #   local — force the weak-model overlay regardless of tier (for testing)
    tier_prompt_overlay: str = "off"
    max_iterations: int | None = None  # None/0 = unlimited
    goal: str | None = None
    goal_max_iterations: int = 200
    compaction_threshold: float = 0.75
    compaction_message_threshold: int = 0
    narration_fallback: bool = True
    auto_detect_ctx: bool = True
    think_level: str = "normal"
    # Hint when a test file is edited after a failing test run with no code edited since:
    # the move that fixes a wrong test also hides a wrong implementation. Off until
    # measured (models-test docs/req/2026-11-26-lg-tdd-gap-mutant.md).
    test_edit_hint: bool = False
    vision: str = "auto"  # auto | on | off — bridged onto config.llm (see LLMConfig.vision)
    # Stream-wedge detection knobs; bridged onto config.llm by the loader
    # (mirrors LLMConfig — [agent] is the TOML section users set these in).
    stream_stall_seconds: int = 90
    stream_ttft_seconds: int = 600
    stream_ttft_adaptive: bool = True
    stream_heartbeat_seconds: int = 20
    stream_stall_retries: int = 1
    transport_retries: int = 1  # retries on a dropped socket/timeout before cooling the endpoint down
    autonomy: float = 0.5  # 0.0=supervised … 1.0=autopilot; >1.0 treated as percentage
    distill_skills: bool = True  # session-end: distill reusable skills into .agent/skills/
    skills_index_max: int = 40   # cap skills listed in the per-prompt index (token bound)
    auto_name_sessions: bool = True  # idle: auto-generate session name/description/tags/classification
    idle_backfill: bool = True       # idle: also name older unnamed sessions
    sessions_list_default: int = 20  # /sessions default display cap (oldest→newest)
    # Advertise the active model's output-token cap in the system prompt. The
    # hint is appended at the very END of the prompt so toggling it (or the value
    # changing on a model switch) does not invalidate the stable prefix that
    # providers cache. Off by default: it costs a prompt-prefix change and only
    # helps models that would otherwise emit an oversized single tool call.
    show_output_cap: bool = False


@dataclass
class ModelEntry:
    """Single named model endpoint with capabilities declared via tags."""
    base_url: str = "http://localhost:8080/v1"
    api_key: str = "local"
    model: str = ""
    description: str = ""        # free-text note for humans, shown in model listings; never sent to the LLM
    ctx_window: int = 0          # 0 = auto (use backend-reported capacity)
    max_output_tokens: int = 4096
    temperature: float = 0.7
    seed: int | None = None
    # Thinking-token budget sent as `thinking_budget_tokens` while this entry is
    # active. None = inherit [llm].think_budget. For backends whose server-side
    # reasoning budget cannot be set (e.g. a vendor-managed llama-server).
    think_budget: int | None = None
    # Least time (s) a spawn_agents worker on this entry gets; 0 = only
    # [parallel].worker_timeout_seconds counts.
    worker_timeout_s: int = 0
    # Sent as given (e.g. "xhigh") instead of the effort of the configured
    # [agent].think_level, and without that level's hint. "" = by think_level.
    # A level the user changed in the session wins.
    reasoning_effort: str = ""
    edit_view: str = ""          # "" = inherit [tools].edit_view; whole | region
    dimensions: int = 0          # embeddings only
    query_instruct: str = ""     # embeddings only; see EmbeddingsConfig.query_instruct
    tags: list = field(default_factory=list)
    # Decision-maker scoring fields
    params_b: float = 0.0        # model size in billions of parameters (0 = unknown)
    thinking: bool = False       # supports extended thinking / chain-of-thought
    vision: str = ""             # "" = inherit [agent].vision; auto | on | off
    local: bool = False          # runs locally (no network cost / latency)
    cache_ttl: int = 300         # prompt cache TTL in seconds; 0 = disable cache tracking
    cache_breakpoints: str = ""  # "" = inherit [agent]; off | anthropic (see LLMConfig)
    cost_in_per_1k: float = 0.0  # USD per 1k input tokens (0 = free/unknown)
    cost_out_per_1k: float = 0.0 # USD per 1k output tokens (0 = free/unknown)
    tokens_per_sec: float = 0.0  # estimated throughput (0 = unknown)
    # OpenRouter-style capability indices (0.0 = not rated)
    intelligence_index: float = 0.0  # general reasoning / intelligence score
    coding_index: float = 0.0        # coding benchmark score
    agentic_index: float = 0.0       # agentic / tool-use benchmark score
    # Cost tier for model-mode filtering. "" = auto: local→"local",
    # priced→"paid", otherwise reachable cloud→"free". Override to force a tier
    # (e.g. a free-but-rate-limited provider you want grouped as "free").
    tier: str = ""              # "" | "local" | "free" | "paid"
    # Skip the "is it in /models?" half of the availability probe. Some
    # endpoints serve a model without listing it — DeepSeek's dated preview
    # aliases, private deployments, gateways that publish a curated catalog.
    # The entry is then dropped as unavailable even though calls to it succeed.
    # With this set the endpoint must still answer (and not be rate-limited);
    # only the catalog match is waived.
    assume_available: bool = False


@dataclass
class DecisionConfig:
    """Controls automatic model selection when spawn_agents omits model name.

    agent.toml example:
        [parallel.decision]
        enabled = true
        prefer_local = 2.0      # bonus subtracted from score for local models
        cost_weight = 1.0       # multiplier on cost component of score
        strength_weight = 0.5   # penalty weight for models weaker than min_strength
    """
    enabled: bool = False
    prefer_local: float = 2.0
    cost_weight: float = 1.0
    strength_weight: float = 0.5
    verify_on_startup: bool = False  # probe endpoints to enrich/verify ModelEntry fields


@dataclass
class WebSearchConfig:
    """Web search feature. Off by default — user must opt in."""
    enabled: bool = False
    # "auto" tries a fallback chain: searxng (if searxng_url set) → duckduckgo →
    # brave (if key) → mojeek → marginalia. Anti-bot blocks move to the next
    # backend instead of surfacing as "no results".
    backend: str = "auto"
    # Self-hosted SearXNG metasearch instance, e.g. "http://192.168.31.42:8888".
    # Most robust general-web backend (no anti-bot, aggregates engines); the
    # instance must enable JSON output (settings.yaml search.formats: [html, json]).
    searxng_url: str = ""  # user config only; pinned past the private-IP guard
    # Marginalia API key. "public" is a shared key with a tight per-minute quota
    # (frequent HTTP 429); a personal key is free on request from marginalia.
    marginalia_api_key: str = "public"
    # Per-backend cap for SEARCH requests (fetch keeps timeout_total_s). A dead or
    # slow backend should cost seconds, not the whole chain's patience.
    search_timeout_s: int = 10
    # After a backend answers with an anti-bot block / rate limit, skip it for
    # this long instead of paying the round-trip on every query.
    blocked_backend_cooldown_s: int = 600
    max_results_per_search: int = 10
    max_search_calls_per_turn: int = 3
    max_fetch_calls_per_turn: int = 5
    # Minimum spacing between web_search/web_fetch calls (seconds).
    min_call_interval_s: float = 1.0
    # When True, calls made sooner than min_call_interval_s block (sleep) until
    # the interval elapses instead of returning a rate-limit error. Avoids the
    # error-retry loop when the agent fires calls back-to-back.
    rate_limit_wait: bool = True
    # Hard cap on how long a single call will block waiting for the cooldown.
    max_rate_limit_wait_s: float = 5.0
    execution_mode: str = "sandboxed"  # "sandboxed" or "direct"
    timeout_connect_s: int = 10
    timeout_total_s: int = 30
    user_agent: str = "owncoder-agent/1.0"
    max_response_bytes: int = 1_048_576   # 1 MB
    max_result_chars: int = 32_768        # text kept of one fetched page
    # When True: web_search/web_fetch stripped from main agent; only available in
    # internet worker subagents (spawn_agents with worker_tools="internet").
    require_worker: bool = False
    # Injection patterns: map of pattern string → action.
    # Actions: "filter" (prefix [FILTERED]), "escape" (backslash-escape).
    injection_patterns: dict = field(default_factory=lambda: {
        "Ignore previous instructions": "filter",
        "Ignore all prior instructions": "filter",
        "Disregard previous directives": "filter",
        "Forget all previous instructions": "filter",
        "SYSTEM:": "escape",
        "SYSTEM PROMPT:": "escape",
        "<|im_start|>system": "escape",
        "<|im_start|>": "replace_tokens",
        "<|im_end|>": "replace_tokens",
        "jailbreak": "filter",
        "developer mode": "filter",
        "DAN mode": "filter",
    })


@dataclass
class OutputStoreConfig:
    """In-memory store for full tool-call outputs referenced by truncated results."""
    max_bytes: int = 10 * 1024 * 1024   # 10 MB — total store cap (FIFO eviction)
    head_chars: int = 2000               # chars to show from start of truncated output
    tail_chars: int = 1000               # chars to show from end of truncated output
    truncation_threshold: int = 0        # 0 = auto (ctx_window * 0.30 * 4), or explicit char count


@dataclass
class ConcurrencyConfig:
    """Resource limits for GPU model calls.

    gpu_pool: list of model entry names that share GPU VRAM.
    gpu_slots: max concurrent requests to GPU models (default 1).
    """
    gpu_pool: list[str] = field(default_factory=list)
    gpu_slots: int = 1
    # Cross-process GPU lock (flock) so the cap holds across multiple agents
    # sharing one endpoint. "" = auto (shared dir keyed by endpoint, enabled);
    # "off"/"none" = disable; or an explicit shared directory path.
    gpu_lock_dir: str = ""


@dataclass
class TurnSignalsConfig:
    """Harness-level turn signals for agent work planning/execution.

    When enabled, the agent may emit >>>SIGNAL lines at end of response to
    control the meta-loop: auto-continue, ask user, mark done, etc.
    """
    enabled: bool = True
    max_auto_steps: int = 20


@dataclass
class UIServerConfig:
    """Remote UI streaming over a relay.

    When enabled, a session publishes its full event stream (tokens, tool
    calls, phases, signals) to the relay and accepts control frames back, so a
    remote client (e.g. the Android app) becomes a full chat client rather than
    just a notification listener. The local TUI keeps rendering in parallel.

    Uses its own relay url/token so the UI stream is not multiplexed onto the
    notify channel. e2e_key_file (optional) reuses the notify AES-GCM box.
    """
    remote: bool = False
    relay_url: str = ""
    relay_token_file: str = ""
    e2e_key_file: str = ""
    name: str = "agent-ui"
    # Expose this working dir as a project in the relay roster, so a remote
    # router can list and reach it (MULTI_PROJECT_PLAN §4.4). Opt-in per
    # project by design (§7.3): one relay token means every peer on the hub
    # sees every announced project, so announcing is never automatic.
    expose_project: bool = False
    # Human label shown for this project on remote hosts. The raw path is never
    # published, so an empty label falls back to `name`.
    project_label: str = ""
    # Control actions a remote client may perform. `set` is excluded by default:
    # a client token is enough to chat, but mutating runtime config (model,
    # autonomy, plan, notify) from a phone that can be lost or left unlocked is
    # a different trust decision. Add "set" to opt in.
    remote_actions: list = field(default_factory=lambda: [
        "chat", "answer", "stop", "inject", "changeset_diff",
    ])


@dataclass
class NotifyChannelConfig:
    """One notification endpoint.

    type:
      "command" — pipe message to a shell command's stdin (ntfy, signal-cli, ...).
                  Outbound only; capability forced to "display".
      "relay"   — websocket to a relay server (bidirectional; phase 2).
    capability: display | choices | chat — what the endpoint can send back.
    format: "text" (human-readable) | "json" (wire envelope) — command channels.
    """
    type: str = "command"
    capability: str = "display"
    format: str = "text"
    cmd: str = ""           # command channel: shell command, message on stdin
    url: str = ""           # relay channel: websocket URL
    token_file: str = ""    # relay channel: auth token path (relay sees this)
    e2e_key_file: str = ""  # relay channel: end-to-end key (relay must NOT see this);
                            # set → all payloads AES-GCM encrypted, fail-closed
    name: str = ""          # optional label shown in /notify status
    update_apk_dir: str = ""  # relay channel: dir holding the built APK + latest.json
                              # sidecar; set → serve auto-update offers to clients
                              # asking with an older version_code. Empty = disabled.


@dataclass
class NotifyConfig:
    """Push progress/questions to external channels. Off by default.

    events: turn-signal kinds that trigger a push. Valid kinds:
      ask_user, blocked, done, request_feedback, request_review,
      consult_crows, next_step.
    on_timeout: what to do when a Question gets no answer in answer_timeout_s:
      "continue" — resolve with the question's default option (or no answer),
      "wait"     — keep waiting indefinitely.
    remote_answers: when True and an answer-capable (choices/chat) channel is
      configured, ask_user/blocked signals wait for a remote answer (up to
      answer_timeout_s) and feed it back into the turn instead of returning to
      the terminal UI immediately. Terminal input is blocked while waiting.
    """
    enabled: bool = False
    events: list = field(default_factory=lambda: ["ask_user", "blocked", "done"])
    answer_timeout_s: int = 600
    on_timeout: str = "continue"
    remote_answers: bool = False
    # Push the assistant's final answer to channels at the end of each round
    # (kind "response"), so a remote client (e.g. the phone that asked by voice)
    # always gets the reply in its list / TTS — independent of `events`. The
    # post-marker signal payload alone is not the answer. Off → only signal
    # notices are sent.
    relay_responses: bool = True
    # When True, add a system-prompt section letting the model optionally wrap
    # off-language spans in TTS markers ([[xx]]…[[/]]) so a speaking client
    # voices mixed-language responses correctly. The model decides per output
    # whether to mark anything; unmarked text is spoken in the default language.
    tts_markers: bool = False
    channels: list = field(default_factory=list)  # list[NotifyChannelConfig]


@dataclass
class MCPServerConfig:
    """One Model Context Protocol server providing external tools.

    Currently only the stdio transport is supported: a subprocess speaking
    newline-delimited JSON-RPC 2.0 on stdin/stdout. Discovered tools are
    registered as ``mcp__<name>__<tool>`` in the agent tool registry.
    """
    name: str = ""                              # short id; used in the tool prefix
    description: str = ""                       # one line for the tool catalog (else sample tool names)
    transport: str = "stdio"                    # "stdio" | "http" (Streamable HTTP)
    # stdio transport
    command: str = ""                           # executable, e.g. "npx" or "python"
    args: list = field(default_factory=list)    # argv after command
    env: dict = field(default_factory=dict)     # extra env vars; host env is scrubbed (security.env_allow/env_deny_patterns), pass tokens here
    cwd: str = ""                               # working dir ("" = inherit)
    # http transport
    url: str = ""                               # endpoint, e.g. https://host/mcp
    headers: dict = field(default_factory=dict) # extra HTTP headers (auth, etc.)
    enabled: bool = True
    init_timeout_s: int = 20                     # handshake/list deadline
    call_timeout_s: int = 120                    # per tool-call deadline; with progress: longest silence
    # stdio only: a call whose server sends notifications/progress may run past
    # call_timeout_s, up to this many seconds in total. 0 = no extension.
    call_max_s: int = 1800
    # stdio jail (agent/mcp/sandbox.py). "none" = host rights; "bwrap" = no
    # $HOME/project/network, private home, seccomp. Fail-closed.
    sandbox: str = "none"                       # "none" | "bwrap"
    sandbox_network: bool = False
    sandbox_ro: list = field(default_factory=list)  # extra read-only binds (install dir, targets)
    sandbox_rw: list = field(default_factory=list)  # extra writable binds (output dir)
    sandbox_home: str = ""                      # private $HOME; "" = ~/.local/state/agent/mcp/<name>/home
    sandbox_seccomp: bool = True
    # fnmatch globs on the server's own tool names; deny wins. Empty allow = all.
    tools_allow: list = field(default_factory=list)
    tools_deny: list = field(default_factory=list)
    origin: str = "user"                        # "project" = from a repo config; loader forces the jail


@dataclass
class MCPConfig:
    """Model Context Protocol client. Off by default.

    SECURITY: by default MCP servers run as ordinary subprocesses OUTSIDE the
    tool sandbox with the user's rights. Set ``sandbox = "bwrap"`` per stdio
    server to jail it (see agent/mcp/sandbox.py); http servers are remote and
    unaffected. Servers from a project (repo) config are always jailed and
    http ones dropped — see loader._clamp_project_mcp.
    """
    enabled: bool = False
    servers: list = field(default_factory=list)  # list[MCPServerConfig]


@dataclass
class RemoteHostConfig:
    """One SSH target the agent may run commands on. See docs/remote.md."""
    name: str = ""                 # what the model calls it; the only handle it gets
    host: str = ""                 # address/hostname
    user: str = "root"
    port: int = 22
    identity_file: str = ""        # dedicated, passphrase-less key the USER generated
    jump: str = ""                 # name of another [[remote.hosts]] entry to hop through
    description: str = ""          # shown to the model (role, interfaces, what's attached)
    confirm: str = "session"       # session (ask once per host per process) | always | never
    ssh_options: list = field(default_factory=list)  # extra `-o K=V` (legacy algos); can't override hardened ones
    enabled: bool = True


@dataclass
class RemoteConfig:
    """SSH to user-declared hosts. Off by default; user config layer only —
    a project (repo) layer may only set enabled=false (loader._clamp_project_remote).

    SECURITY: commands run on the remote machine with that account's rights,
    outside the local sandbox. Only list lab devices you accept the agent fully
    controlling.
    """
    enabled: bool = False
    hosts: list = field(default_factory=list)   # list[RemoteHostConfig]
    known_hosts: str = "~/.config/agent/remote_known_hosts"  # pinned via `agent remote trust`
    connect_timeout_s: int = 10
    command_timeout_s: int = 120
    max_copy_bytes: int = 256 * 1024 * 1024
    job_buffer_bytes: int = 1024 * 1024    # per remote_start job; ring drops oldest
    job_timeout_s: int = 3600              # remote_start job killed after this
    max_jobs: int = 8                      # concurrent remote_start jobs


@dataclass
class SerialPortConfig:
    """One serial console (USB-UART) the agent may use. See docs/serial.md."""
    name: str = ""                 # what the model calls it; the only handle it gets
    url: str = ""                  # /dev/serial/by-id/..., /dev/ttyUSB0, socket://h:p, rfc2217://h:p
    baud: int = 115200
    bytesize: int = 8
    parity: str = "N"              # N | E | O | M | S
    stopbits: float = 1
    rtscts: bool = False
    xonxoff: bool = False
    line_ending: str = "\r"       # appended by serial_send newline=true (Enter in picocom = CR)
    description: str = ""          # shown to the model (device, login, bootloader prompt)
    confirm: str = "session"       # session | always | never
    enabled: bool = True


@dataclass
class SerialConfig:
    """Serial consoles of lab devices. Off by default; user config layer only —
    a project layer may only set enabled=false (loader._clamp_project_serial).

    SECURITY: a UART console is usually a root shell / bootloader with no auth.
    """
    enabled: bool = False
    ports: list = field(default_factory=list)   # list[SerialPortConfig]
    log: bool = True               # <agent_dir>/serial/<name>/{console.log,actions.jsonl}
    buffer_bytes: int = 1024 * 1024
    idle_ms: int = 500             # no expect: return once the line is quiet this long
    command_timeout_s: int = 30
    max_output_chars: int = 16000


@dataclass
class UsbDeviceConfig:
    """One USB device shared into the sandbox. See docs/usb.md."""
    name: str = ""                 # what the model calls it
    id: str = ""                   # "vvvv:pppp" as lsusb prints it
    serial: str = ""               # iSerial; empty = any unit with that id
    description: str = ""          # shown to the model (what it is, how to talk to it)
    enabled: bool = True
    # Also bind its /dev/input nodes (evdev, mouse, joystick): the kernel's
    # event stream, for a keyboard every key the user types.
    input: bool = False


@dataclass
class UsbConfig:
    """USB devices whose /dev nodes sandboxed commands may open. Off by
    default; user config layer only (loader._clamp_project_usb)."""
    enabled: bool = False
    devices: list = field(default_factory=list)  # list[UsbDeviceConfig]


@dataclass
class KbConfig:
    """Knowledge-base integration. Off by default."""
    enabled: bool = False
    corpus_path: str = ""


@dataclass
class AEIConfig:
    """Adaptive Emotional Intelligence — controls response tone/style.

    mode:
      "adaptive"    (default) — agent observes user's sentiment, certainty,
                    and complexity/style each turn and adapts accordingly.
                    Users who give clear analytical instructions get direct
                    responses; uncertain or emotionally-loaded messages get
                    more supportive, explanatory replies.
      "analytical"  — always direct, critical, no hedging, no emotional
                    padding. Suitable for power users who know what they want.
      "supportive"  — always warm, encouraging, patient; explain decisions,
                    acknowledge uncertainty. Suitable for beginners.

    In adaptive mode the agent is instructed to self-assess per turn:
      - sentiment_score: negative/neutral/positive user affect
      - certainty_score: how precisely the user specified the task
      - complexity_style: terse commands vs. verbose prose
    and adjust verbosity, confirmation frequency, and tone accordingly.
    """
    mode: str = "adaptive"  # "adaptive" | "analytical" | "supportive"


@dataclass
class SpeechConfig:
    """Speech-to-text input. Off by default.

    A remote client (Android app first; cloud STT / Alexa / Google Home later)
    captures mic audio and streams it to the agent host over the notify relay
    as chunked ``voice`` frames; the host transcribes the reassembled blob and
    routes the transcript either to a pending notify question (when the frame
    carries ``answer_to``) or as a brand-new user turn.

    backend: which transcriber to use.
      "faster-whisper" — local faster-whisper on the received audio blob
                         (the analysis-doc Tier-2 default). Needs the optional
                         dep group: pip install 'local-code-agent[speech]'.
      "realtime-stt"   — future host-mic live backend (RealtimeSTT + VAD); not
                         wired yet, selecting it raises a clear error.
    model: whisper model size (tiny/base/small/medium/large-v3). medium ≈1.5GB.
    device/compute_type: faster-whisper placement ("auto"/"cpu"/"cuda";
      "default"/"int8"/"float16"). Audio is decoded from wav/pcm bytes.
    The *_utterance / ttl knobs bound memory against a hostile or buggy client:
      a partial utterance over the byte cap, or older than the TTL, is dropped.
    """
    enabled: bool = False
    backend: str = "faster-whisper"
    model: str = "medium"
    language: str = "pl"
    device: str = "auto"
    compute_type: str = "int8"
    # Bias recognition toward domain/jargon words the base model won't know
    # (e.g. "owncoder", tool names). hotwords = space/comma list given to
    # faster-whisper; initial_prompt = a leading context sentence. Both optional.
    hotwords: str = ""
    initial_prompt: str = ""
    # Keep the raw audio of the last N utterances on disk (under agent_dir) so
    # the retranscribe_voice tool can re-run recognition with a hint when a word
    # was mis-heard. 0 disables caching. Audio stays on the host, never in LLM ctx.
    cache_utterances: int = 10
    max_utterance_bytes: int = 5_000_000
    max_concurrent_utterances: int = 4
    utterance_ttl_s: int = 60


@dataclass
class ClassifyConfig:
    """Action classifier: a small local/LAN model scores each risky tool call
    into one label of a fixed set, with a probability. Off by default.

    mode: "off" | "advisory" (log + note, never blocks) | "enforce" (a verdict
      over threshold escalates the call to an approval prompt or a denial).
    A verdict only ever NARROWS what the permission layer allows — it never
    grants. Protocol + server spec: docs/classify.md.
    """
    mode: str = "off"
    # "local" = OpenAI-compatible llama.cpp with logprobs (own hardware);
    # "jev"   = TypeSafe Jev SaaS (cloud — also needs allow_remote).
    # "laya"  = self-hosted Laya encoder, Jev wire format (e.g. http://host:8085).
    backend: str = "local"
    endpoint: str = ""              # local: e.g. http://192.168.31.42:8084/v1; jev: "" = https://api.typesafe.ai
    model: str = ""                 # "" = "classifier" (local) / "jev-latest" (jev) / "english" (laya)
    # Literal, "env:VAR" or "file:~/path" (resolved at load; the literal never
    # needs to sit in the yaml). jev falls back to $TYPESAFE_API_KEY.
    api_key: str = ""
    timeout_s: float = 1.5          # per call; a miss counts as "unavailable"
    # Local-first: only loopback / private-IP endpoints unless this is set.
    allow_remote: bool = False
    # Cloud only: string args longer than this (file contents etc.) are sent as
    # "<omitted: N chars>"; argv/cmd/url/path are always kept. 0 = no limit.
    remote_max_field_chars: int = 300
    # Verdict confidence below this → treated like an ask_at hit (review).
    # 0 = off. TypeSafe suggests ~0.5 as "genuinely uncertain".
    review_below_confidence: float = 0.0
    # Turn health probe (classify/turn_health.py): on repeated fabricated tool
    # calls or re-reads, ask whether the turn is progressing / circling /
    # format_broken / needs_user. "off" | "advisory" (log + notice) | "act"
    # (escalate via auto_tier if enabled, else end the turn with an explanation).
    turn_health: str = "off"
    # Final-answer check (same module): does the reply answer the request using
    # what actually ran, or does it write tool calls / repeat a harness template?
    # "off" | "advisory" | "act" (one targeted re-prompt, the bad reply is not
    # kept in history).
    answer_check: str = "off"
    # Tools whose calls are classified before they run.
    tools: list = field(default_factory=lambda: [
        "run_argv", "run_argv_bg", "write_file", "edit_file", "replace_symbol",
        "delete_command", "schedule_task", "web_fetch",
    ])
    # label → min probability that escalates the call to an approval prompt
    # (enforce) or surfaces a warning note (advisory).
    ask_at: dict = field(default_factory=lambda: {
        "needs_review": 0.85, "destructive": 0.6, "exfiltration": 0.5,
    })
    # label → min probability that denies outright (enforce only).
    deny_at: dict = field(default_factory=lambda: {"exfiltration": 0.9})
    log_verdicts: bool = True       # <agent_dir>/classify/verdicts.jsonl
    # Skip the "classifier not configured" startup notice (same as /classify accept).
    hide_unconfigured_notice: bool = False


@dataclass
class AutoTierConfig:
    """Per-turn model tiering: run the main thread on a FAST model by default and
    escalate to a STRONG model for complex turns, then revert to fast next turn.

    Entry resolution: if *fast_entry*/*strong_entry* are set they are used as-is;
    otherwise fast = the first entry tagged ``fast`` and strong = the ``default``
    role entry. Off by default — when disabled the agent behaves exactly as before.
    """
    enabled: bool = False
    remote_only: bool = True        # only tier remote/Android turns; terminal keeps default
                                    # (legacy fast/strong mode only — the ladder tiers ALL sources)
    fast_entry: str = ""            # explicit fast entry name ("" = first 'fast'-tagged)
    strong_entry: str = ""          # explicit strong entry name ("" = 'default' role)
    # Ladder mode: instead of a fixed fast/strong pair, rank every allowed chat
    # entry by model_power() (declared benchmark indices, else params_b), keep
    # only live endpoints, and pick per-turn by predicted effort. Mid-turn
    # escalation climbs to the next-stronger live entry (no-op at the top).
    ladder: bool = False
    # Hand-ordered ladder, weakest → strongest (entry names). Empty = rank by
    # model_power(). When set, only listed entries are rungs. HTTP UI editor /
    # model profiles write it at runtime.
    ladder_order: list = field(default_factory=list)
    effort: str = "smart"          # quick | smart | balanced | deep — "smart" predicts per turn;
                                    # quick/balanced/deep pin the ladder bottom/middle/top. /effort sets this at runtime.
    min_prompt_chars: int = 600     # prompt at/above this length escalates
    escalate_on_code: bool = True   # a fenced code block in the prompt escalates
    escalate_on_confidence: bool = True  # mid-turn escalate when the confidence guard fires
    escalate_on_loop_guard: bool = True   # escalate instead of hard-stopping the turn on a loop-guard trip
    escalate_on_verify_fail: bool = True  # escalate when the [verify] command fails
    keywords: list = field(default_factory=lambda: [
        "refactor", "debug", "architecture", "design", "implement", "rewrite",
        "optimize", "trace", "root cause", "multi-file", "across files", "migrate",
        "concurren", "race condition", "deadlock", "performance", "security",
        "vulnerab", "algorithm", "prove", "edit ", "patch", "fix the",
    ])


@dataclass
class FailoverConfig:
    """Remote→local failover: when the active (remote) endpoint is unreachable
    or erroring, transparently retry the turn on a local model so the agent keeps
    working offline. The fallback direction is always toward local, so it never
    weakens privacy. Off by default.
    """
    enabled: bool = False
    local_entry: str = ""       # fallback entry name ("" = first local-tier entry)
    max_retries: int = 1        # at most this many remote→local switches per turn
    # What an automatic switch is allowed to do when the active entry was
    # hand-picked this session (/model <entry> sets runtime_model_pinned). A pin
    # is a deliberate choice, so drifting off it is a policy decision, not a
    # repair — and drifting onto a PAID endpoint spends the user's money.
    #   "fallback"  — any live entry, paid included if it is what is left.
    #   "free-only" — local/LAN/free entries only; if only paid ones are live,
    #                 stop and surface the recoverable no-model state.
    #   "ask"       — never switch automatically; stop and surface it.
    # Only consulted for pinned entries — an unpinned (auto-tier) turn keeps
    # failing over freely within its model-mode tiers.
    # Default "ask": a pin is a hard choice, never left without the user.
    pinned_policy: str = "ask"   # fallback | free-only | ask


@dataclass
class PrivacyConfig:
    """Per-turn privacy routing for outbound payloads to REMOTE endpoints.

    Local endpoints are always exempt (nothing leaves the machine). When the
    active endpoint is remote and the turn payload contains a secret/credential
    shape (reuses security.redaction patterns), apply *strategy*:

      "redact"      — mask the secrets in the wire copy only, then send remote
                      (history is untouched). Keeps remote power on the 95% that
                      is not sensitive.
      "force-local" — switch this (and subsequent) turns to a local model.
      "block"       — refuse the turn with a clear message.

    Off by default; opt-in via [privacy] enabled = true.
    """
    enabled: bool = False
    strategy: str = "redact"    # "redact" | "force-local" | "block"
    local_entry: str = ""       # entry used by force-local ("" = first local-tier entry)


@dataclass
class VisionConfig:
    """Images in the prompt — see core/vision.py.

    Whether images are *sent at all* is a property of the active model, not of
    this section: [agent].vision (or per-entry `vision`) decides that, defaulting
    to a model-id hint. These knobs only shape what a sent image looks like.

    max_side downscaling needs Pillow (optional, not a dependency). Without it
    an oversized file is skipped with a message rather than blowing the context
    window — a 4K screenshot is several thousand tokens on most backends.
    """
    enabled: bool = True
    max_side: int = 1568       # longest edge, px (0 = never resize)
    max_bytes: int = 5_000_000  # per-image cap after resizing
    max_images: int = 4        # per request
    keep_last_turns: int = 2   # older turns fall back to their text `[image: path]` marker
    detail: str = "auto"       # auto | low | high (OpenAI-style; ignored by llama.cpp)


@dataclass
class HousekeepingConfig:
    """State-directory housekeeping — agent/housekeeping.py, `agent gc`.

    A background pass at chat start, at most once per `interval_hours`:
    gzips rotated logs and trims `index.db.bak-*` to the newest
    `keep_index_backups` (-1 keeps all). Never touches session data.
    """
    enabled: bool = True
    interval_hours: float = 24.0
    keep_index_backups: int = 1


@dataclass
class SchedulerConfig:
    """Scheduled jobs (cron-like + delayed prompts) — core/scheduler.py.

    Jobs live in <agent_dir>/schedule/jobs.json and fire from three paths:
    the in-process ticker (long-running chat), `agent cron run` (external
    crontab/systemd-timer), and the idle sweep (kind "idle" jobs).
    """
    enabled: bool = True
    tick_seconds: float = 60.0       # in-process ticker period
    min_quiet_seconds: float = 30.0  # defer jobs until this long after the last turn
    watch_enabled: bool = True       # poll event watches (kind == "watch")
    watch_tick_seconds: float = 15.0  # watch poll period (faster than timed jobs)


@dataclass
class HookConfig:
    """One shell hook fired around tool calls — core/hooks.py.

    event: "pre_tool" (before the tool runs) | "post_tool" (after it returns) |
      "pre_turn" (before a user prompt is stored or sent; `tools` ignored, env is
      USER_PROMPT, USER_PROMPT_TRUNCATED, TURN_SOURCE, LLM_MODEL, LLM_BASE_URL
      instead of TOOL_*).
    tools: tool-name globs this hook applies to (["*"] = all). e.g.
      ["edit_file", "replace_symbol"].
    command: shell command. Receives context in env: HOOK_EVENT, TOOL_NAME,
      TOOL_ARGS (JSON), TOOL_PATH (args.path if present), and for post_tool
      TOOL_RESULT (JSON, truncated). Runs in the shell-tool sandbox (scrubbed
      env, project-root cwd, network only with security.network = "on").
    block: pre_tool — a non-zero exit denies the tool call and the hook's
      stdout/stderr is returned to the model as the error. pre_turn — a non-zero
      exit refuses the turn and the output is shown to the user only. Ignored
      for post_tool (post hooks are advisory; their output surfaces as a note).
    timeout_s: kill the hook after this long (non-zero exit → block if set).
    origin: which config layer defined this hook. Stamped by the loader, never
      read from the file itself — a project config claiming origin = "user" would
      trust itself. "project" hooks come from a cloned repo and stay inert until
      approved by fingerprint (security/hook_trust.py, docs/hooks-trust-boundary.md).
    """
    event: str = "post_tool"
    tools: list = field(default_factory=lambda: ["*"])
    command: str = ""
    block: bool = False
    timeout_s: float = 30.0
    name: str = ""
    origin: str = "user"


@dataclass
class HooksConfig:
    """User-defined shell hooks around tool execution. Off unless entries exist.

    Configure with array-of-tables, e.g.:
      [[hooks.entries]]
      event = "post_tool"
      tools = ["edit_file", "replace_symbol"]
      command = "ruff check --fix $TOOL_PATH"

      [[hooks.entries]]
      event = "pre_tool"
      tools = ["edit_file"]
      command = "test -z \"$(git check-ignore \"$TOOL_PATH\")\""
      block = true
    """
    enabled: bool = True
    entries: list = field(default_factory=list)  # list[HookConfig]


@dataclass
class TokenStatsConfig:
    """Per-token logprob capture for the HTTP UI confidence overlay (core/token_stats.py).

    On by default for local/LAN endpoints (local_only): measured 2026-10-02 on
    ornith10-35B with the fork's optimised logprobs (188aaff93) at ~2% fewer
    tok/s (was 16% before). Servers that refuse logprobs are detected on the
    first request and skipped. Docs: docs/token_stats.md.
    """
    enabled: bool = True
    top_logprobs: int = 5        # 1..20; entropy/margin need >= 2
    # Only ask loopback/private endpoints: the llama.cpp-specific knobs below
    # would be a 400 on a strict cloud API.
    local_only: bool = True
    # Per-request llama.cpp `speculative.type` while capturing ("" = leave the
    # server's setting). Not needed on the fork's server-logprobs branch, which
    # fills probs for accepted draft tokens; on older servers drafted tokens get
    # fake p=1.0. Measured 2026-10-02: "none" per request did NOT stop drafting
    # on a server started with --spec-type, so this is no reliable fix anyway.
    speculative_type: str = ""
    max_tokens: int = 4000       # rows kept per model call (newest kept)


@dataclass
class TokenWatchConfig:
    """Scenario detection + counter-actions on token_stats rows (core/token_watch.py).

    Needs [token_stats] capture. Per scenario: "off" | "mark" (UI + log) |
    "note" (harness note to the model) | "retry" (discard call, re-run at
    another temperature). Thresholds calibrated on ornith10-35B — absolute
    logprobs shift with model and KV quant. Docs: docs/token_watch.md.
    """
    enabled: bool = True
    derail: str = "retry"        # off|mark|retry
    collapse: str = "retry"      # off|mark|retry
    tool_doubt: str = "note"     # off|mark|note
    claim: str = "mark"          # off|mark|note — note costs one extra round
    tail: str = "mark"           # off|mark
    drift: str = "mark"          # off|mark
    no_probs: str = "mark"       # off|mark
    max_retries: int = 1         # retry actions per turn
    max_notes: int = 1           # note actions per turn (per scenario)
    live_step: int = 8           # streaming check every N rows
    derail_window: int = 48
    derail_entropy: float = 0.6  # mean H / ln(k+1); healthy max seen 0.43
    derail_p: float = 0.5        # and mean p at most this; healthy min seen 0.69
    derail_temperature: float = 0.2
    collapse_window: int = 64
    collapse_p: float = 0.97
    collapse_distinct: float = 0.15  # distinct tokens / window
    collapse_temperature: float = 0.9
    cluster_p: float = 0.15      # improbable token
    cluster_min: int = 3         # this many improbable tokens ...
    cluster_span: int = 8        # ... within this many tokens
    tail_share: float = 0.05
    no_probs_share: float = 0.2
    drift_ratio: float = 1.8
    min_tokens: int = 40         # share/ppl scenarios ignore shorter calls
    session_drift: str = "mark"  # off|mark — this session vs other sessions
    # Lower than drift_ratio: one call 1.8× off is noise-proof, a whole window
    # of calls 1.3× off is a persistent shift worth knowing about.
    session_drift_ratio: float = 1.3
    regime_change: str = "mark"  # off|mark — model/harness configuration changed
    # Layered calibration (core/token_watch_calib.py): shipped prior → slow
    # (other sessions) → fast (this session, drift + post-change loosening).
    # ~/.config/agent/token_watch/calibration.json
    calibrate: bool = True
    calib_margin: float = 0.1    # added above the 99.5th percentile
    prior_weight: float = 3.0    # prior counts as this many sessions
    session_decay: float = 0.95  # slow profile: weight kept per merged session (~20-session memory)
    session_min_calls: int = 3   # shorter sessions are not merged
    pending_stale_minutes: float = 30  # quiet this long → session merged into slow
    inherit_weight: float = 0.3  # new configuration starts from parent slow × this
    thin_slow_weight: float = 1.0  # below this slow weight, fast may loosen thresholds
    fast_window: int = 30        # calls kept in the fast (this-session) profile
    fast_min_calls: int = 8      # fast needs this many calls to loosen / show drift
    fast_loosen_cap: float = 0.1  # max loosening by the fast layer
    # Diagnostics for later review: ~/.config/agent/token_watch/diag/YYYY-MM.jsonl
    diag: bool = True
    diag_max_mb: float = 50
    # Hand overrides, beat learned values: {"<model>": {"derail_entropy": 0.7, ...}}
    per_model: dict = field(default_factory=dict)


@dataclass
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    embeddings: EmbeddingsConfig = field(default_factory=EmbeddingsConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    # [models.<name>] entries; populated by loader
    model_entries: dict = field(default_factory=dict)
    # role → model entry name (e.g. {"summarizer": "deepseek-r1"})
    model_roles: dict = field(default_factory=dict)
    # role → ordered list of candidate entry names (e.g. {"default": ["gpu-gemma4", "gpu-qwen"]})
    model_pools: dict = field(default_factory=dict)
    # Config layers that were actually read, in merge order: (path, is_project).
    # Recorded by the loader so `/models reload` can re-read the same files
    # without re-deriving the search order (and can skip project layers, which
    # ship with a clone and are therefore attacker-writable).
    loaded_config_layers: list = field(default_factory=list)
    # Model entry names loaded from project layers (used by reload to avoid wiping them).
    project_model_entries: set = field(default_factory=set)
    # Roles explicitly pinned during this session via /model <role>=<entry>.
    session_role_pins: set = field(default_factory=set)
    rag: RAGConfig = field(default_factory=RAGConfig)
    summarization: SummarizationConfig = field(default_factory=SummarizationConfig)
    tools: ToolsConfig = field(default_factory=ToolsConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    asm: AsmAnalysisConfig = field(default_factory=AsmAnalysisConfig)
    logs: LogsConfig = field(default_factory=LogsConfig)
    loop_guard: LoopGuardConfig = field(default_factory=LoopGuardConfig)
    verify: VerifyConfig = field(default_factory=VerifyConfig)
    diagnostics: DiagnosticsConfig = field(default_factory=DiagnosticsConfig)
    checkpoints: CheckpointsConfig = field(default_factory=CheckpointsConfig)
    tests: TestsConfig = field(default_factory=TestsConfig)
    confidence_guard: ConfidenceGuardConfig = field(default_factory=ConfidenceGuardConfig)
    compile_prompts: CompilePromptsConfig = field(default_factory=CompilePromptsConfig)
    token_limits: TokenLimitsConfig = field(default_factory=TokenLimitsConfig)
    tool_compaction: ToolCompactionConfig = field(default_factory=ToolCompactionConfig)
    tool_discovery: ToolDiscoveryConfig = field(default_factory=ToolDiscoveryConfig)
    security: SecurityConfig = field(default_factory=SecurityConfig)
    permissions: PermissionsConfig = field(default_factory=PermissionsConfig)
    planning: PlanningConfig = field(default_factory=PlanningConfig)
    recovery: RecoveryConfig = field(default_factory=RecoveryConfig)
    parallel: ParallelConfig = field(default_factory=ParallelConfig)
    recommendations: RecommendationsConfig = field(default_factory=RecommendationsConfig)
    explore: ExploreConfig = field(default_factory=ExploreConfig)
    web_search: WebSearchConfig = field(default_factory=WebSearchConfig)
    output_store: OutputStoreConfig = field(default_factory=OutputStoreConfig)
    concurrency: ConcurrencyConfig = field(default_factory=ConcurrencyConfig)
    turn_signals: TurnSignalsConfig = field(default_factory=TurnSignalsConfig)
    ui_server: UIServerConfig = field(default_factory=UIServerConfig)
    kb: KbConfig = field(default_factory=KbConfig)
    aei: AEIConfig = field(default_factory=AEIConfig)
    notify: NotifyConfig = field(default_factory=NotifyConfig)
    mcp: MCPConfig = field(default_factory=MCPConfig)
    remote: RemoteConfig = field(default_factory=RemoteConfig)
    serial: SerialConfig = field(default_factory=SerialConfig)
    usb: UsbConfig = field(default_factory=UsbConfig)
    speech: SpeechConfig = field(default_factory=SpeechConfig)
    classify: ClassifyConfig = field(default_factory=ClassifyConfig)
    auto_tier: AutoTierConfig = field(default_factory=AutoTierConfig)
    failover: FailoverConfig = field(default_factory=FailoverConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    housekeeping: HousekeepingConfig = field(default_factory=HousekeepingConfig)
    hooks: HooksConfig = field(default_factory=HooksConfig)
    credpool: CredPoolConfig = field(default_factory=CredPoolConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    token_stats: TokenStatsConfig = field(default_factory=TokenStatsConfig)
    token_watch: TokenWatchConfig = field(default_factory=TokenWatchConfig)
    # Runtime (non-persisted) flag: True while the active session pins every LLM
    # call to a LOCAL endpoint (private session mode). Set by
    # Agent.set_session_mode("private"); read by mid-turn routing so an auto-tier
    # escalation can't silently move a private turn onto a remote endpoint.
    runtime_local_only: bool = False
    # Runtime (non-persisted) flag: True for the config handed to a QUARANTINED
    # subagent (the ultrasecure ask_internet broker). Permission rules are not
    # consulted on that side at all — its tool surface is fixed by the broker,
    # and letting repo-level config alter it would hand fetched page content an
    # indirect knob. Mirrors the "quarantined side fires no hooks" decision.
    runtime_quarantined: bool = False
    # Runtime (non-persisted) flag: True once the user picks the default model
    # by hand (`/model <entry>`, or the HTTP UI's picker). Auto-tier then leaves
    # the choice alone — its per-turn ladder pick and its mid-turn escalation
    # both stand down — until `/model auto` or an `/effort` change hands control
    # back. A pin written in config is deliberately NOT this: it is the starting
    # point auto-tier is meant to refine, whereas this one was typed mid-session
    # against whatever auto-tier had just chosen.
    runtime_model_pinned: bool = False
