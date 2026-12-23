"""Persistent long-term memory: what the agent learned from web searches in earlier sessions.

Stored in a second Chroma collection (`udaplay_memory`) inside the same `chromadb/` folder.
Each entry = the question (embedded), the answer, its source URLs and a timestamp.
Entries expire after `ttl_days` so time-sensitive facts ("working on right now") don't go stale.
"""
from __future__ import annotations

import hashlib
import time

from .config import MEMORY_COLLECTION, MEMORY_TTL_DAYS, get_embedding_function

SEP = " | "


class LongTermMemory:
    def __init__(self, client, name: str = MEMORY_COLLECTION, ttl_days: float = MEMORY_TTL_DAYS):
        # Reuse the client of the VectorStoreManager (same path, same settings).
        self.client, self.name, self.ttl_days = client, name, ttl_days
        self.collection = self._open()

    def _open(self):
        return self.client.get_or_create_collection(
            name=self.name,
            embedding_function=get_embedding_function(),
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return self.collection.count()

    def remember(self, question: str, answer: str, sources: list[str]) -> None:
        key = "mem-" + hashlib.sha1(question.strip().lower().encode()).hexdigest()[:16]
        self.collection.upsert(
            ids=[key],
            documents=[question],  # we match new questions against past questions
            metadatas=[{
                "question": question,
                "answer": answer,
                "sources": SEP.join(sources),
                "saved_at": time.time(),
            }],
        )

    def recall(self, query: str, k: int = 2) -> list[dict]:
        """Return non-expired memories shaped like dataset hits (the evaluator judges relevance)."""
        total = self.count()
        if total == 0:
            return []
        res = self.collection.query(query_texts=[query], n_results=min(k + 3, total))
        now, out = time.time(), []
        for meta, dist in zip(res["metadatas"][0], res["distances"][0]):
            if (now - meta["saved_at"]) / 86400 > self.ttl_days:
                continue
            saved = time.strftime("%Y-%m-%d", time.gmtime(meta["saved_at"]))
            out.append({
                "name": f"Memory: {meta['question']}",
                "kind": "memory",
                "similarity": round(1 - dist, 3),
                "document": f"[Learned from an earlier web search on {saved}] "
                            f"Q: {meta['question']} A: {meta['answer']}",
                "sources": [s for s in meta["sources"].split(SEP) if s],
            })
        return out[:k]

    def entries(self) -> list[dict]:
        got = self.collection.get(include=["metadatas"])
        return [
            {"question": m["question"], "answer": m["answer"], "sources": m["sources"].split(SEP),
             "saved": time.strftime("%Y-%m-%d %H:%M", time.gmtime(m["saved_at"]))}
            for m in got["metadatas"]
        ]

    def clear(self) -> None:
        try:
            self.client.delete_collection(self.name)
        except Exception:
            pass  # collection did not exist yet
        self.collection = self._open()
