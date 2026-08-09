"""Simple heading-based markdown chunker. Good enough for a small, curated
policy corpus where each ## section is a self-contained unit of policy —
no need for a recursive/token-window splitter at this corpus size."""
from __future__ import annotations

import os
import re

from app.rag.base import Chunk

TOPIC_BY_FILENAME = {
    "hardship_programs.md": "hardship",
    "settlement_policy.md": "settlement",
    "fees_and_interest.md": "fees",
    "faq.md": "general",
}


def load_corpus(corpus_dir: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    for filename in sorted(os.listdir(corpus_dir)):
        if not filename.endswith(".md"):
            continue
        topic = TOPIC_BY_FILENAME.get(filename, "general")
        path = os.path.join(corpus_dir, filename)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        chunks.extend(_split_sections(filename, topic, text))
    return chunks


def _split_sections(doc_id: str, topic: str, text: str) -> list[Chunk]:
    # Split on markdown ## headings, or on **Q: ...** bullets (the FAQ file's
    # per-question format) -- either way, each resulting section is one
    # self-contained retrievable unit instead of the whole file collapsing
    # into a single chunk when there are no ## headings at all.
    sections = re.split(r"\n(?=##? |\*\*Q:)", text.strip())
    out = []
    for section in sections:
        section = section.strip()
        if not section:
            continue
        heading_match = re.match(r"^#+\s*(.+)", section) or re.match(r"^\*\*(Q:.+?)\*\*", section)
        heading = heading_match.group(1).strip() if heading_match else doc_id
        out.append(Chunk(doc_id=doc_id, topic=topic, heading=heading, text=section))
    return out
