"""Vector database behind one small interface: ChromaDB (default) or FAISS.

Both return cosine similarity, so the MIN_SCORE threshold means the same thing in each.
"""
import json
import os

import numpy as np
from langchain_core.documents import Document


class FaissStore:
    """Exact cosine search with FAISS.

    Text and metadata are saved as JSON instead of LangChain's pickle file,
    because loading a tampered pickle file can run code.
    """

    def __init__(self, embeddings, folder="faiss_db"):
        import faiss
        self._faiss = faiss
        self.embeddings = embeddings
        self.index_path = os.path.join(folder, "index.faiss")
        self.docs_path = os.path.join(folder, "docs.json")
        os.makedirs(folder, exist_ok=True)
        self.index, self.docs = None, []
        if os.path.exists(self.index_path) and os.path.exists(self.docs_path):
            self.index = faiss.read_index(self.index_path)
            with open(self.docs_path, encoding="utf-8") as f:
                self.docs = json.load(f)

    def _save(self):
        self._faiss.write_index(self.index, self.index_path)
        with open(self.docs_path, "w", encoding="utf-8") as f:
            json.dump(self.docs, f, ensure_ascii=False)

    def _unit(self, vectors):
        v = np.array(vectors, dtype="float32")
        self._faiss.normalize_L2(v)
        return v

    def add_documents(self, docs):
        vectors = self._unit(self.embeddings.embed_documents([d.page_content for d in docs]))
        if self.index is None:
            self.index = self._faiss.IndexFlatIP(vectors.shape[1])  # inner product of unit vectors = cosine
        self.index.add(vectors)
        self.docs += [{"text": d.page_content, "metadata": d.metadata} for d in docs]
        self._save()

    def delete_source(self, source):
        old = [i for i, d in enumerate(self.docs) if d["metadata"].get("source") == source]
        if old:
            self.index.remove_ids(np.array(old, dtype="int64"))  # later rows shift down, like the list
            drop = set(old)
            self.docs = [d for i, d in enumerate(self.docs) if i not in drop]
            self._save()

    def all_documents(self):
        return [Document(page_content=d["text"], metadata=d["metadata"]) for d in self.docs]

    def search(self, query, k=4):
        if not self.docs:
            return []
        scores, ids = self.index.search(self._unit([self.embeddings.embed_query(query)]), min(k, len(self.docs)))
        return [(Document(page_content=self.docs[i]["text"], metadata=self.docs[i]["metadata"]), float(s))
                for s, i in zip(scores[0], ids[0])]


class ChromaStore:
    def __init__(self, embeddings, folder="chroma_db"):
        from langchain_chroma import Chroma
        self.db = Chroma(collection_name="docs", embedding_function=embeddings,
                         persist_directory=folder,
                         collection_metadata={"hnsw:space": "cosine"})

    def add_documents(self, docs):
        self.db.add_documents(docs)

    def delete_source(self, source):
        ids = self.db.get(where={"source": source})["ids"]
        if ids:
            self.db.delete(ids=ids)

    def all_documents(self):
        data = self.db.get()
        return [Document(page_content=t, metadata=m) for t, m in zip(data["documents"], data["metadatas"])]

    def search(self, query, k=4):
        return self.db.similarity_search_with_relevance_scores(query, k=k)


def make_store(embeddings, suffix=""):
    name = os.getenv("VECTOR_DB", "chroma").strip().lower()
    if name == "chroma":
        return ChromaStore(embeddings, "chroma_db" + suffix)
    if name == "faiss":
        return FaissStore(embeddings, "faiss_db" + suffix)
    raise ValueError("VECTOR_DB must be chroma or faiss")
