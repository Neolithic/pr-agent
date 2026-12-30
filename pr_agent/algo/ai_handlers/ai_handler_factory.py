"""Choose the AI handler that ``config.ai_handler`` names."""

from importlib import import_module

from pr_agent.algo.ai_handlers.base_ai_handler import BaseAiHandler
from pr_agent.config_loader import get_settings

# Handler classes by setting value; imported on use, so an optional dependency (LangChain) is only
# needed when its handler is selected.
AI_HANDLER_CLASS_PATHS = {
    "litellm": "pr_agent.algo.ai_handlers.litellm_ai_handler.LiteLLMAIHandler",
    "openai": "pr_agent.algo.ai_handlers.openai_ai_handler.OpenAIHandler",
    "langchain": "pr_agent.algo.ai_handlers.langchain_ai_handler.LangChainOpenAIHandler",
    "pi_harness": "pr_agent.algo.ai_handlers.pi_harness_ai_handler.PiHarnessAIHandler",
}


def configured_ai_handler_name() -> str:
    """Return the normalised ``config.ai_handler`` value, ``litellm`` when unset."""
    return str(get_settings().config.get("ai_handler", "litellm") or "litellm").strip().lower()


def create_configured_ai_handler() -> BaseAiHandler:
    """Instantiate the handler ``config.ai_handler`` names (a factory for ``PRAgent(ai_handler=...)``)."""
    name = configured_ai_handler_name()
    try:
        module_path, _, class_name = AI_HANDLER_CLASS_PATHS[name].rpartition(".")
    except KeyError:
        raise ValueError(
            f"Unknown config.ai_handler {name!r}; expected one of {sorted(AI_HANDLER_CLASS_PATHS)}"
        ) from None
    return getattr(import_module(module_path), class_name)()
