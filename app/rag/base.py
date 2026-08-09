from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class Chunk:
    doc_id: str
    topic: str
    heading: str
    text: str


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


class Retriever(ABC):
    @abstractmethod
    def build(self, chunks: list[Chunk]) -> None:
        raise NotImplementedError

    @abstractmethod
    def retrieve(self, query: str, top_k: int, topic_boost: list[str] | None = None) -> list[RetrievedChunk]:
        """
        topic_boost: dialogue-state-driven hint (e.g. ["hardship", "fees"] when
        the state machine is in the hardship-handling state) — retrieval isn't
        just similarity search, it's gated/weighted by where the conversation
        currently is, same as a production collections bot would need.
        """
        raise NotImplementedError
