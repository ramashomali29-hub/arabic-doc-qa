"""Splitting a law into searchable chunks, and merging search rankings.

Used by the app and by finetune/, so the model is trained and measured on the same chunks it will search.
"""
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from articles import split_sections


def build_chunks(pages, source, ocr_pages=()):
    """pages: list of (page_number, text). Chunks never mix two articles and start with the article number."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = []
    for s in split_sections(pages):
        title = f"المادة {s['number']}\n" if s["number"] else ""
        meta = {"source": source, "page": s["page"] - 1, "ocr": s["page"] in ocr_pages}
        if s["number"]:
            meta["article"] = s["number"]
        chunks += [Document(page_content=title + t, metadata=meta) for t in splitter.split_text(s["text"])]
    return chunks


def fuse(rankings, k):
    """Merge rankings of (document, score or None) into the k best articles.

    Returns [{"doc": best chunk, "score": its score}]. Documents without articles are ranked by chunk.
    """
    groups = {}
    for ranking in rankings:
        for rank, (d, score) in enumerate(ranking):
            article = d.metadata.get("article")
            key = (d.metadata["source"], article) if article else d.page_content
            group = groups.setdefault(key, {"doc": d, "score": score, "points": []})
            if group["score"] is None and score is not None:
                group.update(doc=d, score=score)
            group["points"].append(1 / (20 + rank))
    # only the best 3 chunks count, so long articles do not win just by being long
    return sorted(groups.values(), key=lambda g: -sum(sorted(g["points"])[-3:]))[:k]
