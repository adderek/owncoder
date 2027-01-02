"""Configuration package for local-code-agent."""
from .models import (
    LLMConfig,
    EmbeddingsConfig,
    AgentConfig,
    RAGConfig,
    AsmAnalysisConfig,
    ToolsConfig,
    RevisionsConfig,
    ThemeConfig,
    UIConfig,
    CompilePromptsConfig,
    LoopGuardConfig,
    VerifyConfig,
    LogsConfig,
    TokenLimitsConfig,
    ToolCompactionConfig,
    SecurityConfig,
    PlanningConfig,
    RecoveryConfig,
    WebSearchConfig,
    ExploreConfig,
    OutputStoreConfig,
    TurnSignalsConfig,
    ModelEntry,
    AEIConfig,
    Config,
)
from .loader import (
    load_config, check_reachability,
    _apply_env_overrides, _merge_obj, _merge, _load_file, env_locked_roles,
)
from .registry import ModelRegistry, active_mode, entry_tier, mode_allows, MODE_TIERS


def make_registry(config: Config) -> ModelRegistry:
    return ModelRegistry(
        config.model_entries,
        config.model_roles,
        config.model_pools,
        mode=active_mode(config),
    )


__all__ = [
    "LLMConfig", "EmbeddingsConfig", "AgentConfig", "RAGConfig", "AsmAnalysisConfig",
    "ToolsConfig", "RevisionsConfig", "ThemeConfig", "UIConfig", "CompilePromptsConfig",
    "LoopGuardConfig", "VerifyConfig", "LogsConfig", "TokenLimitsConfig", "ToolCompactionConfig",
    "SecurityConfig", "PlanningConfig", "RecoveryConfig", "WebSearchConfig", "OutputStoreConfig", "TurnSignalsConfig", "ModelEntry", "AEIConfig", "Config",
    "load_config", "check_reachability",
    "_apply_env_overrides", "_merge_obj", "_merge", "_load_file", "env_locked_roles",
    "ModelRegistry", "make_registry", "active_mode", "entry_tier", "mode_allows", "MODE_TIERS",
]
