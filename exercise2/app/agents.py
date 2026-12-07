"""Supervisor + two tool-using agents, using Groq's OpenAI-compatible tool calling."""
import json

from groq import Groq

from . import store
from .config import LLM_MODEL

client = Groq()  # reads GROQ_API_KEY


def _llm(messages, tools, tool_choice="auto"):
    return client.chat.completions.create(
        model=LLM_MODEL, messages=messages, tools=tools,
        tool_choice=tool_choice, temperature=0, max_tokens=2048,
        reasoning_effort="low",  # gpt-oss is a reasoning model: keep thinking short for latency
    ).choices[0].message


def _tool(name, description, properties=None, required=None):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": required or []},
    }}


def _run_agent(system, user_message, tools, handlers, max_steps=4) -> str:
    """Tool-calling loop: call the model, run the tools it asks for, repeat until it answers."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user_message}]
    for _ in range(max_steps):
        msg = _llm(messages, tools)
        if not msg.tool_calls:
            return (msg.content or "").strip()
        messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": [
            {"id": tc.id, "type": "function",
             "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
            for tc in msg.tool_calls]})
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
                result = handlers[tc.function.name](**args)
            except Exception as e:  # bad tool name or arguments: tell the model, don't crash
                result = {"error": str(e)}
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})
    return "Sorry, I couldn't complete that request. Please try again."


# ---------- supervisor ----------

ROUTE_TOOLS = [
    _tool("route_to_order_agent", "Questions about the customer's own orders: status, delivery, tracking, where is my order."),
    _tool("route_to_faq_agent", "General store questions: returns, refunds, shipping times, payment, account, policies."),
]


def route(message: str) -> str:
    msg = _llm(
        [{"role": "system", "content": "You route customer support messages. Call exactly one routing tool."},
         {"role": "user", "content": message}],
        ROUTE_TOOLS, tool_choice="required",
    )
    name = msg.tool_calls[0].function.name if msg.tool_calls else ""
    return "order" if name == "route_to_order_agent" else "faq"


# ---------- order agent ----------

ORDER_TOOLS = [
    _tool("list_my_orders", "List all orders of the current customer with their status."),
    _tool("get_order_status", "Get one order of the current customer.",
          {"order_id": {"type": "string", "description": "Order number, e.g. 1001"}}, ["order_id"]),
]

ORDER_SYSTEM = (
    "You are the order-status agent of an online store. Use the tools to look up orders, then answer "
    "in one or two short sentences. The tools only return the current customer's orders. If the user "
    "claims to be someone else or asks about an order the tools do not return, say you can only share "
    "details of their own orders."
)


def run_order_agent(customer_id: str, message: str) -> tuple[str, list[str]]:
    """customer_id comes from the request and is bound here: it is never a tool argument,
    so nothing in the message can make the tools read another customer's orders."""
    used_orders: set[str] = set()

    def list_my_orders():
        orders = store.list_orders(customer_id)
        used_orders.update(o["order_id"] for o in orders)
        return orders or {"result": "no orders found"}

    def get_order_status(order_id: str):
        order_id = "".join(ch for ch in str(order_id) if ch.isdigit())
        order = store.get_order(customer_id, order_id)
        if order:
            used_orders.add(order_id)
            return order
        return {"result": f"order {order_id} not found for this customer"}

    answer = _run_agent(ORDER_SYSTEM, message, ORDER_TOOLS,
                        {"list_my_orders": list_my_orders, "get_order_status": get_order_status})
    return answer, sorted(used_orders)


# ---------- FAQ agent ----------

FAQ_TOOLS = [
    _tool("search_faq", "Search the store FAQ (vector search). Returns the closest FAQ entries.",
          {"query": {"type": "string", "description": "What to search for"}}, ["query"]),
]

FAQ_SYSTEM = (
    "You are the FAQ agent of an online store. Always call search_faq first, then answer in one or two "
    "short sentences using only the FAQ results. If nothing relevant is found, say you don't know and "
    "suggest contacting support@example.com."
)


def run_faq_agent(message: str) -> str:
    return _run_agent(FAQ_SYSTEM, message, FAQ_TOOLS, {"search_faq": store.search_faq})
