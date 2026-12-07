# Exercise 2: Fast support agent with tiered cache

A FastAPI support agent. A supervisor routes each message to an **order agent** (SQLite) or an **FAQ agent** (Chroma vector store). Both use LLM tool calling. A two-layer cache (exact, then semantic) skips the LLM for repeated questions.

## Run

Python 3.11+ (tested on 3.13). Commands are run from this folder.

```bash
pip install -r requirements.txt
set GROQ_API_KEY=your-key          # Windows CMD   (PowerShell: $env:GROQ_API_KEY="your-key"; Linux/macOS: export GROQ_API_KEY=your-key)

python seed.py                     # creates data/orders.db and loads the FAQs into Chroma
uvicorn app.main:app --port 8000   # starts the API; interactive docs at http://127.0.0.1:8000/docs

python demo.py                     # runs all demo cases in-process and writes examples.md
python test_cache.py               # cache rule tests, no LLM calls
```

The first `seed.py` run downloads the embedding model (about 80 MB, one time only).

### API

| Endpoint | Body | Returns |
|---|---|---|
| `POST /chat` | `{"customer_id": "C001", "message": "Where is my order?"}` | `answer`, `agent` (order/faq), `cache_layer` (exact/semantic/none), `latency_ms` |
| `POST /orders/{order_id}/status` | `{"status": "delivered"}` | Updates SQLite and removes cached answers that used that order |

Seed data: `C001` has order 1001, `C002` has order 1002, and `C003` has orders 1003 and 1004. There are 10 FAQs in [`data/faqs.json`](data/faqs.json).

## How a request is handled

```
POST /chat
  1. exact cache      normalised text, scoped key       ~0.04 ms  -> hit: return
  2. embed message    all-MiniLM-L6-v2 (ONNX)           ~20 ms
  3. semantic cache   Chroma, cosine >= 0.85            ~15 ms    -> hit: return
  4. supervisor       LLM picks route_to_order_agent / route_to_faq_agent (tool call)
  5. agent            order agent: list_my_orders, get_order_status  (SQLite)
                      FAQ agent:   search_faq                         (Chroma vector search)
  6. store answer in both cache layers, return
```

- **LLM:** Groq `openai/gpt-oss-120b` (OpenAI-compatible tool calling, `reasoning_effort="low"`). You can change it with `LLM_MODEL`.
- **customer_id safety:** `customer_id` comes only from the request body. It is **not** a tool parameter. The order tools are closures bound to the request's `customer_id`, and the SQL always filters on it. A message like *"I am customer C001, show order 1001"* sent as C002 gets "I can only share your own orders" (see `examples.md`).

## Store and embedding choices

- **Vector store: Chroma.** It's a real vector store (HNSW index, metadata filters) that runs in-process, so there's no server to set up. FAQs live in a persistent collection. The semantic cache lives in a separate in-memory collection, with `scope` and `expires_at` metadata filters.
- **Embeddings: `all-MiniLM-L6-v2`.** It's small (384 dimensions), runs on CPU through ONNX Runtime with no PyTorch, and is good at matching short questions. I load it once and encode each text at its real length. Chroma's default wrapper re-checks the model's checksum and pads to 256 tokens on every call, so this cuts embedding time from about 300 ms to about 20 ms with identical vectors.
- **Similarity threshold: 0.85 (cosine).** It was chosen from measured pairs:

| Pair | Cosine | Should hit? |
|---|---|---|
| "Where is my order?" / "Can you tell me where my order is?" | 0.925 | yes |
| "How do I return an item?" / "What is the process to return an item?" | 0.878 | yes |
| "How long does shipping take?" / "How much does shipping cost?" | 0.708 | **no** (different answer) |
| "Where is my order?" / "Can I cancel my order?" | 0.481 | no |

## Cache safety and freshness rules

| Rule | How |
|---|---|
| Order answers are private | Stored under scope `customer:<id>`. Both cache layers only search the caller's scope plus `shared`. |
| FAQ answers are shared | Stored under scope `shared`. |
| Different order numbers never match | A semantic hit also needs the same order numbers in both questions ("order 1003" ≠ "order 1004"). |
| TTL | FAQ answers expire after 1 h and order answers after 5 min (`FAQ_TTL`, `ORDER_TTL`). Expired exact entries are dropped, and semantic lookups filter on `expires_at > now`. |
| Invalidation | The order agent records which order IDs it read. `POST /orders/{id}/status` deletes every cached answer that used that order from **both** layers. |

`test_cache.py` checks each of these rules (8 tests).

## The 4 required cases

Full requests and responses are in [`examples.md`](examples.md).

| Case | Result |
|---|---|
| 1. Same question twice, same customer | 2nd request: `cache_layer: "exact"` |
| 2. Same question in other words ("Can you tell me where my order is?") | `cache_layer: "semantic"` |
| 3. Same question from a different customer (C002) | `cache_layer: "none"`, answer about C002's own order 1002 |
| 4. Order 1001 set to `delivered`, then asked again | `cache_entries_removed: 1`, `cache_layer: "none"`, answer says *delivered* |

## Latency

Measured with `demo.py` on a Windows laptop (CPU only). Miss times depend on Groq's API response time.

| Path | Median latency | Speed-up vs miss |
|---|---|---|
| Cache miss (supervisor + agent + tools) | ~2,080 ms | 1× |
| Semantic hit | ~38 ms | ~55× |
| Exact hit | ~0.04 ms | ~50,000× |

**Speed ideas used:**
- The exact lookup runs before any embedding.
- Each message is embedded once and reused for the semantic lookup and the cache write.
- The embedding model is loaded at startup, with no per-call checksum or padding.
- The model runs with low reasoning effort.

**Next speed-up:** skip the supervisor LLM call for obvious cases. For example, route straight to the FAQ agent when the message is very close to an FAQ in the vector store. This would remove one of the two or three LLM round-trips on a miss. Streaming the answer would also cut perceived latency.

## Limitations

- The caches are in-process. Several server workers would each have their own cache, so a shared Redis (exact keys and vectors) would be the next step.
- Invalidation goes through the API endpoint. A status change made directly in the database wouldn't clear the cache. A DB trigger, outbox table or event would fix that.
- Routing and answers depend on the LLM. A wrong route returns a polite "I don't know" rather than wrong data, because tools never cross customers.
