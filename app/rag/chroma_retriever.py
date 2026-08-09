"""Production-style retriever backed by Chroma (persistent vector DB +
sentence-embedding model). Same Retriever interface as TfidfRetriever, so
this is a drop-in swap via config (rag.engine: chroma) once network access
for the embedding model download is available — e.g. in a real deployment,
not necessarily in an offline demo/CI environment."""
from __future__ import annotations

from app.rag.base import Chunk, Retriever, RetrievedChunk


class ChromaRetriever(Retriever):
    def __init__(self, persist_dir: str, collection_name: str):
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self._collection = None

    def build(self, chunks: list[Chunk]) -> None:
        import chromadb

        client = chromadb.PersistentClient(path=self.persist_dir)
        self._collection = client.get_or_create_collection(self.collection_name)
        # idempotent rebuild
        existing = self._collection.get()
        if existing and existing.get("ids"):
            self._collection.delete(ids=existing["ids"])

        self._collection.add(
            ids=[f"{c.doc_id}::{i}" for i, c in enumerate(chunks)],
            documents=[c.text for c in chunks],
            metadatas=[{"doc_id": c.doc_id, "topic": c.topic, "heading": c.heading} for c in chunks],
        )
        self._chunk_lookup = {f"{c.doc_id}::{i}": c for i, c in enumerate(chunks)}

    def retrieve(self, query: str, top_k: int, topic_boost: list[str] | None = None) -> list[RetrievedChunk]:
        if self._collection is None:
            raise RuntimeError("Retriever.build() must be called before retrieve()")

        where = {"topic": {"$in": topic_boost}} if topic_boost else None
        result = self._collection.query(query_texts=[query], n_results=top_k, where=where)

        out = []
        ids = result.get("ids", [[]])[0]
        distances = result.get("distances", [[]])[0]
        for _id, dist in zip(ids, distances):
            chunk = self._chunk_lookup.get(_id)
            if chunk:
                out.append(RetrievedChunk(chunk=chunk, score=1.0 - dist))
        return out
