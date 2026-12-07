"""Fast support agent: FastAPI + supervisor/tool agents + two-layer cache."""
from time import perf_counter

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from . import agents, store
from .cache import TieredCache

app = FastAPI(title="Fast Support Agent")
cache = TieredCache()
store.embed("warm up")  # load the embedding model at startup, not on the first request


class ChatRequest(BaseModel):
    customer_id: str
    message: str


class StatusUpdate(BaseModel):
    status: str


@app.post("/chat")
def chat(req: ChatRequest):
    start = perf_counter()

    def reply(answer, agent, layer, **extra):
        return {"answer": answer, "agent": agent, "cache_layer": layer,
                "latency_ms": round((perf_counter() - start) * 1000, 2), **extra}

    # Layer 1: exact match (no embedding needed)
    hit = cache.get_exact(req.customer_id, req.message)
    if hit:
        return reply(hit["answer"], hit["agent"], "exact")

    # Layer 2: semantic match. The message is embedded once and reused for the cache write.
    embedding = store.embed(req.message)
    hit = cache.get_semantic(req.customer_id, req.message, embedding)
    if hit:
        return reply(hit["answer"], hit["agent"], "semantic", similarity=hit["similarity"])

    agent = agents.route(req.message)
    if agent == "order":
        answer, order_ids = agents.run_order_agent(req.customer_id, req.message)
    else:
        answer, order_ids = agents.run_faq_agent(req.message), []

    cache.put(req.customer_id, req.message, embedding, answer, agent, order_ids)
    return reply(answer, agent, "none")


@app.post("/orders/{order_id}/status")
def update_order_status(order_id: str, body: StatusUpdate):
    if not store.set_order_status(order_id, body.status):
        raise HTTPException(404, f"order {order_id} not found")
    removed = cache.invalidate_order(order_id)
    return {"order_id": order_id, "status": body.status, "cache_entries_removed": removed}


@app.get("/health")
def health():
    return {"status": "ok"}
