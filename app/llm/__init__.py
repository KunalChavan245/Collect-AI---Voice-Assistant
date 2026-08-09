from app.config import LLMConfig
from app.llm.base import LLMProvider


def get_llm_provider(cfg: LLMConfig) -> LLMProvider:
    if cfg.provider == "claude":
        from app.llm.claude_llm import ClaudeLLM

        return ClaudeLLM(cfg.model)
    if cfg.provider == "mock":
        from app.llm.mock_llm import MockLLM

        return MockLLM()
    raise ValueError(f"Unknown LLM provider: {cfg.provider}")


__all__ = ["LLMProvider", "get_llm_provider"]
