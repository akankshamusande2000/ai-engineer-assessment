"""Create the SQLite orders database and load the FAQs into Chroma. Safe to re-run."""
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from app.config import DATA_DIR, DB_PATH, FAQ_FILE  # noqa: E402

ORDERS = [
    # order_id, customer_id, item, status
    ("1001", "C001", "Wireless headphones", "shipped"),
    ("1002", "C002", "Running shoes", "processing"),
    ("1003", "C003", "Coffee maker", "delivered"),
    ("1004", "C003", "Backpack", "shipped"),
]


def seed_orders():
    DATA_DIR.mkdir(exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DROP TABLE IF EXISTS orders")
        conn.execute("""CREATE TABLE orders (
            order_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL, item TEXT NOT NULL,
            status TEXT NOT NULL, updated_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
        conn.execute("CREATE INDEX idx_orders_customer ON orders(customer_id)")
        conn.executemany("INSERT INTO orders (order_id, customer_id, item, status) VALUES (?, ?, ?, ?)", ORDERS)
    print(f"seeded {len(ORDERS)} orders into {DB_PATH}")


def seed_faqs():
    from app.store import embed, faq_collection
    faqs = json.loads(FAQ_FILE.read_text(encoding="utf-8"))
    existing = faq_collection.get()["ids"]
    if existing:
        faq_collection.delete(ids=existing)
    faq_collection.add(
        ids=[f"faq-{i}" for i in range(len(faqs))],
        embeddings=[embed(f["question"]) for f in faqs],
        documents=[f["question"] for f in faqs],
        metadatas=[{"answer": f["answer"]} for f in faqs],
    )
    print(f"loaded {len(faqs)} FAQs into Chroma")


if __name__ == "__main__":
    seed_orders()
    seed_faqs()
