from app.config import RAGConfig
from app.rag import build_retriever


def test_retrieval_finds_relevant_settlement_chunk():
    retriever = build_retriever(RAGConfig(engine="tfidf"))
    results = retriever.retrieve("what settlement percentage can you offer on my balance", top_k=3)
    topics = [r.chunk.topic for r in results]
    assert "settlement" in topics


def test_retrieval_finds_relevant_hardship_chunk():
    retriever = build_retriever(RAGConfig(engine="tfidf"))
    results = retriever.retrieve("I lost my job and can't pay, is there a hardship program", top_k=3)
    topics = [r.chunk.topic for r in results]
    assert "hardship" in topics


def test_topic_boost_reorders_results_toward_dialogue_state():
    retriever = build_retriever(RAGConfig(engine="tfidf"))
    query = "what are my options"  # deliberately generic
    unboosted = retriever.retrieve(query, top_k=5)
    boosted = retriever.retrieve(query, top_k=5, topic_boost=["hardship"])

    boosted_top_topics = [r.chunk.topic for r in boosted[:2]]
    assert "hardship" in boosted_top_topics
