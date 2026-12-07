"""Two-layer answer cache.

Layer 1 - exact:    dict lookup on the normalised message (microseconds).
Layer 2 - semantic: Chroma vector search over cached questions, hit if cosine similarity >= threshold.

Safety rules
- Order answers are stored under scope "customer:<id>" and only that customer can hit them.
- FAQ answers are stored under scope "shared" and any customer can hit them.
- A semantic hit also needs the same order numbers in both questions,
  so "where is order 1001" can never return the cached answer for order 1002.

Freshness rules
- Every entry has expires_at (FAQ_TTL / ORDER_TTL); expired entries are ignored and dropped.
- invalidate_order(order_id) removes every cached answer that used that order.
"""
import re
import time
import uuid
from collections import defaultdict

import chromadb

from .config import FAQ_TTL, ORDER_TTL, SIM_THRESHOLD

SHARED = "shared"


def normalise(text: str) -> str:
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def order_refs(text: str) -> str:
    """Order-like numbers in the text, e.g. 'order #1001' -> '1001'."""
    return ",".join(sorted(set(re.findall(r"\d{3,}", text))))


class TieredCache:
    def __init__(self, threshold: float = SIM_THRESHOLD):
        self.threshold = threshold
        self.exact: dict[str, dict] = {}
        self.semantic = chromadb.EphemeralClient().get_or_create_collection(
            f"semantic_cache_{uuid.uuid4().hex[:8]}", metadata={"hnsw:space": "cosine"}
        )
        # order_id -> {(exact_key, semantic_id)} for invalidation
        self.by_order: dict[str, set[tuple[str, str]]] = defaultdict(set)

    @staticmethod
    def _scope(customer_id: str, agent: str) -> str:
        return SHARED if agent == "faq" else f"customer:{customer_id}"

    def get_exact(self, customer_id: str, message: str):
        """Layer 1. Needs no embedding, so an exact hit costs well under a millisecond."""
        now = time.time()
        norm = normalise(message)
        # this customer's private entries first, then shared FAQ entries
        for scope in (f"customer:{customer_id}", SHARED):
            key = f"{scope}|{norm}"
            entry = self.exact.get(key)
            if entry:
                if entry["expires_at"] > now:
                    return entry
                self.exact.pop(key, None)  # expired
        return None

    def get_semantic(self, customer_id: str, message: str, embedding: list[float]):
        """Layer 2: nearest cached questions visible to this customer and not expired."""
        now = time.time()
        if self.semantic.count() == 0:
            return None
        res = self.semantic.query(
            query_embeddings=[embedding],
            n_results=3,
            where={"$and": [
                {"scope": {"$in": [f"customer:{customer_id}", SHARED]}},
                {"expires_at": {"$gt": now}},
            ]},
        )
        refs = order_refs(message)
        for meta, dist in zip(res["metadatas"][0], res["distances"][0]):
            similarity = 1 - dist
            if similarity >= self.threshold and meta["refs"] == refs:
                return {**meta, "similarity": round(similarity, 3)}
        return None

    def put(self, customer_id, message, embedding, answer, agent, order_ids=()):
        scope = self._scope(customer_id, agent)
        expires_at = time.time() + (FAQ_TTL if agent == "faq" else ORDER_TTL)
        key = f"{scope}|{normalise(message)}"
        entry = {"answer": answer, "agent": agent, "scope": scope,
                 "expires_at": expires_at, "refs": order_refs(message)}
        self.exact[key] = entry

        sem_id = uuid.uuid4().hex
        self.semantic.add(ids=[sem_id], embeddings=[embedding], documents=[message], metadatas=[entry])
        for oid in order_ids:
            self.by_order[str(oid)].add((key, sem_id))

    def invalidate_order(self, order_id: str) -> int:
        entries = self.by_order.pop(str(order_id), set())
        for key, sem_id in entries:
            self.exact.pop(key, None)
        if entries:
            self.semantic.delete(ids=[sem_id for _, sem_id in entries])
        return len(entries)
