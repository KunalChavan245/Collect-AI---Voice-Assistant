from __future__ import annotations

from abc import ABC, abstractmethod


class LLMProvider(ABC):
    @abstractmethod
    def complete(self, system: str, user: str, temperature: float, max_tokens: int) -> str:
        raise NotImplementedError
