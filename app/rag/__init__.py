from __future__ import annotations

from app.config import RAGConfig
from app.rag.base import Chunk, Retriever, RetrievedChunk
from app.rag.chunking import load_corpus


def build_retriever(cfg: RAGConfig) -> Retriever:
    chunks = load_corpus(cfg.corpus_dir)

    if cfg.engine == "chroma":
        from app.rag.chroma_retriever import ChromaRetriever

        retriever: Retriever = ChromaRetriever(cfg.persist_dir, cfg.collection_name)
    else:
        from app.rag.tfidf_retriever import TfidfRetriever

        retriever = TfidfRetriever()

    retriever.build(chunks)
    return retriever


__all__ = ["Chunk", "Retriever", "RetrievedChunk", "build_retriever", "load_corpus"]
