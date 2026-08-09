"""Zero-dependency-download retriever using TF-IDF + cosine similarity
(scikit-learn). Default engine for reproducible demos/tests with no network
or model-download requirement. The Retriever interface means swapping to the
ChromaRetriever (sentence-embeddings + persistent vector DB) is a one-line
config change, not a rewrite."""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.rag.base import Chunk, Retriever, RetrievedChunk

TOPIC_BOOST_WEIGHT = 0.15


class TfidfRetriever(Retriever):
    def __init__(self):
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        self._chunks: list[Chunk] = []

    def build(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = self._vectorizer.fit_transform([c.text for c in chunks])

    def retrieve(self, query: str, top_k: int, topic_boost: list[str] | None = None) -> list[RetrievedChunk]:
        if self._vectorizer is None:
            raise RuntimeError("Retriever.build() must be called before retrieve()")
        q_vec = self._vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self._matrix)[0]

        scored = []
        for chunk, sim in zip(self._chunks, sims):
            score = float(sim)
            if topic_boost and chunk.topic in topic_boost:
                score += TOPIC_BOOST_WEIGHT
            scored.append(RetrievedChunk(chunk=chunk, score=score))

        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]
