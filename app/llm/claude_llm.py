"""Claude API backend. Requires ANTHROPIC_API_KEY in the environment."""
from __future__ import annotations

import os

from app.llm.base import LLMProvider


class ClaudeLLM(LLMProvider):
    def __init__(self, model: str):
        self.model = model
        self._client = None

    def _client_lazy(self):
        if self._client is None:
            import anthropic

            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "ANTHROPIC_API_KEY not set. Export it, or switch llm.provider to 'mock' "
                    "in the active config profile to demo without a key."
                )
            self._client = anthropic.Anthropic(api_key=api_key)
        return self._client

    def complete(self, system: str, user: str, temperature: float, max_tokens: int) -> str:
        client = self._client_lazy()
        resp = client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(block.text for block in resp.content if getattr(block, "type", "") == "text").strip()
