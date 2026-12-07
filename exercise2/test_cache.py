"""Cache rule tests (no LLM calls). Run: python test_cache.py   (or: pytest test_cache.py)"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from app import cache as cache_module  # noqa: E402
from app.cache import TieredCache  # noqa: E402
from app.store import embed  # noqa: E402


def put(c, customer, message, agent="order", orders=("1001",)):
    c.put(customer, message, embed(message), f"answer for {customer}", agent, list(orders))


def test_exact_hit_same_customer():
    c = TieredCache()
    put(c, "C001", "Where is my order?")
    assert c.get_exact("C001", "where is my order")  # case and punctuation ignored


def test_semantic_hit_paraphrase():
    c = TieredCache()
    put(c, "C001", "Where is my order?")
    q = "Can you tell me where my order is?"
    assert c.get_exact("C001", q) is None
    assert c.get_semantic("C001", q, embed(q))


def test_order_answers_are_private():
    c = TieredCache()
    put(c, "C001", "Where is my order?")
    q = "Where is my order?"
    assert c.get_exact("C002", q) is None
    assert c.get_semantic("C002", q, embed(q)) is None


def test_faq_answers_are_shared():
    c = TieredCache()
    put(c, "C001", "How do I return an item?", agent="faq", orders=())
    assert c.get_exact("C002", "How do I return an item?")


def test_different_order_number_is_not_a_semantic_hit():
    c = TieredCache()
    put(c, "C003", "What is the status of order 1003?", orders=("1003",))
    q = "What is the status of order 1004?"
    assert c.get_semantic("C003", q, embed(q)) is None


def test_different_question_below_threshold():
    c = TieredCache()
    put(c, "C001", "How long does shipping take?", agent="faq", orders=())
    q = "How much does shipping cost?"
    assert c.get_semantic("C001", q, embed(q)) is None


def test_ttl_expiry():
    original = cache_module.ORDER_TTL
    cache_module.ORDER_TTL = 1
    try:
        c = TieredCache()
        put(c, "C001", "Where is my order?")
        assert c.get_exact("C001", "Where is my order?")
        time.sleep(1.2)
        q = "Where is my order?"
        assert c.get_exact("C001", q) is None
        assert c.get_semantic("C001", q, embed(q)) is None
    finally:
        cache_module.ORDER_TTL = original


def test_status_change_invalidates_both_layers():
    c = TieredCache()
    put(c, "C001", "Where is my order?", orders=("1001",))
    assert c.invalidate_order("1001") == 1
    q = "Where is my order?"
    assert c.get_exact("C001", q) is None
    assert c.get_semantic("C001", q, embed(q)) is None


if __name__ == "__main__":
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"\n{len(tests)} passed")
