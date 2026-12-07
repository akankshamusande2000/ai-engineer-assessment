"""Data stores: SQLite for orders, Chroma (vector store) for FAQs."""
import sqlite3
from datetime import datetime, timezone

import os

import chromadb
import numpy as np
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from tokenizers import Tokenizer

from .config import CHROMA_PATH, DB_PATH


class MiniLMEmbedder:
    """all-MiniLM-L6-v2 on ONNX Runtime (the model files Chroma ships, no PyTorch).

    Chroma's own embedding function re-checks the SHA-256 of the 80 MB model archive and pads
    every text to 256 tokens on each call (~300 ms). Here the model is checked once at startup
    and each text is encoded at its real length, so one short message takes a few milliseconds.
    """

    def __init__(self):
        ef = ONNXMiniLM_L6_V2()
        ef._download_model_if_not_exists()  # one-time download + checksum
        self.session = ef.model             # cached onnxruntime.InferenceSession
        self.tokenizer = Tokenizer.from_file(
            os.path.join(ef.DOWNLOAD_PATH, ef.EXTRACTED_FOLDER_NAME, "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)

    def __call__(self, text: str) -> list[float]:
        enc = self.tokenizer.encode(text)
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.array([enc.attention_mask], dtype=np.int64)
        hidden = self.session.run(None, {
            "input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})[0]
        vec = (hidden * mask[..., None]).sum(1) / mask.sum()  # mean pooling
        vec = vec[0] / np.linalg.norm(vec[0])
        return vec.astype(np.float32).tolist()


embed = MiniLMEmbedder()  # embed(text) -> vector; used for FAQs, cache lookup and cache write

chroma = chromadb.PersistentClient(path=str(CHROMA_PATH))
faq_collection = chroma.get_or_create_collection(
    "faqs", embedding_function=None, metadata={"hnsw:space": "cosine"}
)


# ---------- orders (SQLite) ----------

def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def list_orders(customer_id: str) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT order_id, item, status, updated_at FROM orders WHERE customer_id = ?",
            (customer_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_order(customer_id: str, order_id: str) -> dict | None:
    # customer_id in the WHERE clause: a customer can only ever see their own orders
    with _connect() as conn:
        row = conn.execute(
            "SELECT order_id, item, status, updated_at FROM orders "
            "WHERE order_id = ? AND customer_id = ?",
            (order_id, customer_id),
        ).fetchone()
    return dict(row) if row else None


def set_order_status(order_id: str, status: str) -> bool:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _connect() as conn:
        cur = conn.execute(
            "UPDATE orders SET status = ?, updated_at = ? WHERE order_id = ?",
            (status, now, order_id),
        )
    return cur.rowcount > 0


# ---------- FAQs (Chroma) ----------

def search_faq(query: str, k: int = 3) -> list[dict]:
    res = faq_collection.query(query_embeddings=[embed(query)], n_results=k)
    return [
        {"question": doc, "answer": meta["answer"], "similarity": round(1 - dist, 3)}
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]
