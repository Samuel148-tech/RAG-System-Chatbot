"""
indexer.py — Pure-Python numpy vector store (no C++ compilation needed)

Stores embeddings as numpy arrays + pickle files. Cosine similarity search.
Collections:
  - topic_checkpoints
  - hundred_checkpoints
  - raw_chunks
"""
import os
import pickle
import numpy as np
from typing import List, Optional
from sentence_transformers import SentenceTransformer

_MODEL: Optional[SentenceTransformer] = None


def get_model() -> SentenceTransformer:
    global _MODEL
    if _MODEL is None:
        print("[VectorStore] Loading embedding model (all-MiniLM-L6-v2)...")
        _MODEL = SentenceTransformer("all-MiniLM-L6-v2")
        print("[VectorStore] Model loaded.")
    return _MODEL


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between vector a and matrix b (rows)."""
    a_norm = a / (np.linalg.norm(a) + 1e-10)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-10)
    return b_norm @ a_norm


class Collection:
    """A single vector collection backed by numpy arrays + pickle."""

    def __init__(self, name: str, base_dir: str):
        self.name = name
        self.path = os.path.join(base_dir, f"{name}.pkl")
        self._load()

    def _load(self):
        if os.path.exists(self.path):
            with open(self.path, "rb") as f:
                data = pickle.load(f)
            self.ids: List[str] = data["ids"]
            self.documents: List[str] = data["documents"]
            self.metadatas: List[dict] = data["metadatas"]
            self.embeddings: np.ndarray = data["embeddings"]
        else:
            self.ids = []
            self.documents = []
            self.metadatas = []
            self.embeddings = np.empty((0, 384), dtype=np.float32)

    def save(self):
        with open(self.path, "wb") as f:
            pickle.dump({
                "ids": self.ids,
                "documents": self.documents,
                "metadatas": self.metadatas,
                "embeddings": self.embeddings,
            }, f)

    def count(self) -> int:
        return len(self.ids)

    def get_ids(self) -> set:
        return set(self.ids)

    def upsert(self, ids: List[str], documents: List[str],
               metadatas: List[dict], embeddings: np.ndarray):
        """Add or update entries."""
        existing = self.get_ids()
        for i, (id_, doc, meta, emb) in enumerate(zip(ids, documents, metadatas, embeddings)):
            if id_ in existing:
                idx = self.ids.index(id_)
                self.documents[idx] = doc
                self.metadatas[idx] = meta
                self.embeddings[idx] = emb
            else:
                self.ids.append(id_)
                self.documents.append(doc)
                self.metadatas.append(meta)
                if self.embeddings.shape[0] == 0:
                    self.embeddings = emb.reshape(1, -1)
                else:
                    self.embeddings = np.vstack([self.embeddings, emb.reshape(1, -1)])

    def query(self, query_emb: np.ndarray, n_results: int) -> List[dict]:
        if self.count() == 0:
            return []
        n_results = min(n_results, self.count())
        sims = _cosine_sim(query_emb, self.embeddings)
        top_indices = np.argsort(sims)[::-1][:n_results]
        results = []
        for idx in top_indices:
            results.append({
                "id": self.ids[idx],
                "text": self.documents[idx],
                "metadata": self.metadatas[idx],
                "score": float(sims[idx]),
            })
        return results


class VectorStore:
    def __init__(self, persist_dir: str = "./data/vector_store"):
        os.makedirs(persist_dir, exist_ok=True)
        self.persist_dir = persist_dir
        self.model = get_model()
        self.topic_col = Collection("topic_checkpoints", persist_dir)
        self.hundred_col = Collection("hundred_checkpoints", persist_dir)
        self.raw_col = Collection("raw_chunks", persist_dir)
        print(f"[VectorStore] Ready at {persist_dir} — "
              f"topics={self.topic_col.count()}, "
              f"hundreds={self.hundred_col.count()}, "
              f"raw={self.raw_col.count()}")

    def _embed(self, texts: List[str]) -> np.ndarray:
        return self.model.encode(texts, show_progress_bar=False,
                                 convert_to_numpy=True, batch_size=64)

    def _upsert_collection(self, col: Collection, ids, documents, metadatas):
        existing = col.get_ids()
        new_ids, new_docs, new_metas = [], [], []
        for id_, doc, meta in zip(ids, documents, metadatas):
            if id_ not in existing:
                new_ids.append(id_)
                new_docs.append(doc)
                new_metas.append(meta)
        if not new_ids:
            print(f"[VectorStore] {col.name}: all already indexed.")
            return
        print(f"[VectorStore] Embedding {len(new_ids)} items for {col.name}...")
        embs = self._embed(new_docs)
        col.upsert(new_ids, new_docs, new_metas, embs)
        col.save()
        print(f"[VectorStore] {col.name}: indexed {len(new_ids)} items.")

    def index_topic_checkpoints(self, checkpoints):
        from .topic_detector import TopicCheckpoint
        ids = [cp.checkpoint_id for cp in checkpoints]
        documents = [f"Topic: {cp.topic}\n{cp.summary}" for cp in checkpoints]
        metadatas = [{
            "topic": cp.topic,
            "start_msg_idx": cp.start_msg_idx,
            "end_msg_idx": cp.end_msg_idx,
            "message_count": cp.message_count,
        } for cp in checkpoints]
        self._upsert_collection(self.topic_col, ids, documents, metadatas)

    def index_hundred_checkpoints(self, checkpoints):
        ids = [cp.checkpoint_id for cp in checkpoints]
        documents = [cp.summary for cp in checkpoints]
        metadatas = [{
            "start_msg_idx": cp.start_msg_idx,
            "end_msg_idx": cp.end_msg_idx,
            "message_count": cp.message_count,
        } for cp in checkpoints]
        self._upsert_collection(self.hundred_col, ids, documents, metadatas)

    def index_raw_chunks(self, chunks):
        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [{
            "start_msg_idx": c.start_msg_idx,
            "end_msg_idx": c.end_msg_idx,
        } for c in chunks]
        # Batch embed in groups of 500 to avoid OOM
        existing = self.raw_col.get_ids()
        new_ids, new_docs, new_metas = [], [], []
        for id_, doc, meta in zip(ids, documents, metadatas):
            if id_ not in existing:
                new_ids.append(id_)
                new_docs.append(doc)
                new_metas.append(meta)
        if not new_ids:
            print("[VectorStore] raw_chunks: all already indexed.")
            return
        print(f"[VectorStore] Embedding {len(new_ids)} raw chunks...")
        batch = 500
        for i in range(0, len(new_ids), batch):
            b_ids = new_ids[i:i+batch]
            b_docs = new_docs[i:i+batch]
            b_metas = new_metas[i:i+batch]
            embs = self._embed(b_docs)
            self.raw_col.upsert(b_ids, b_docs, b_metas, embs)
            print(f"[VectorStore] raw_chunks: {min(i+batch, len(new_ids))}/{len(new_ids)}")
        self.raw_col.save()
        print(f"[VectorStore] raw_chunks: done.")

    def query_topics(self, query: str, n_results: int = 3) -> List[dict]:
        if self.topic_col.count() == 0:
            return []
        emb = self._embed([query])[0]
        return self.topic_col.query(emb, n_results)

    def query_hundreds(self, query: str, n_results: int = 2) -> List[dict]:
        if self.hundred_col.count() == 0:
            return []
        emb = self._embed([query])[0]
        return self.hundred_col.query(emb, n_results)

    def query_raw(self, query: str, n_results: int = 5) -> List[dict]:
        if self.raw_col.count() == 0:
            return []
        emb = self._embed([query])[0]
        return self.raw_col.query(emb, n_results)

    def get_stats(self) -> dict:
        return {
            "topic_checkpoints": self.topic_col.count(),
            "hundred_checkpoints": self.hundred_col.count(),
            "raw_chunks": self.raw_col.count(),
        }
