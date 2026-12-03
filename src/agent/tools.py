"""Tools the customer-service agent can call: orders, recommendations, cancellation, human handoff.

The customer and store ids come from a ``Session`` that the harness fills in (login,
channel, widget), never from the LLM or from what the customer types. ``make_tools``
binds the session to the tools, so the LLM only sees tools without those parameters.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.agent import mock_backend as backend

STORE_URL = "https://loja.example/p/{sku}"  # .example is a reserved domain, never a real store
LOW_STOCK = 3  # at or below this, the product is flagged as "últimas unidades"
MAX_RECOMMENDATIONS = 5

# The read-only agent of section 5 has no transfer_to_human tool, hence the "if available".
HANDOFF = " (if the transfer_to_human tool is available, use it with reason 'backend_error')."

# HTTP status -> (error code, worth retrying?, what the agent should do)
ERROR_GUIDANCE = {
    401: ("unauthorized", False, "The store's credentials are invalid or expired. Do not retry. Tell the customer you cannot access their orders right now and offer human support" + HANDOFF),
    403: ("forbidden", False, "This session is not allowed to read this store's data. Do not retry. Offer human support" + HANDOFF),
    404: ("customer_not_found", False, "No customer record was found for this session. Ask the customer to make sure they are logged in with the account used for the purchase."),
    429: ("rate_limited", True, "The backend is overloaded. Try once more; if it fails again, ask the customer to try again in a few minutes."),
    500: ("backend_error", True, "The backend failed. Try once more; if it fails again, apologise and offer human support" + HANDOFF),
    503: ("backend_unavailable", True, "The backend is temporarily unavailable. Try once more; if it fails again, ask the customer to try again later or offer human support" + HANDOFF),
}


@dataclass(frozen=True)
class Session:
    """Who the agent is talking to. Set by the harness, not by the LLM."""
    store_id: str
    customer_id: str
    api_token: str


def _error(status: int) -> dict:
    code, retryable, instructions = ERROR_GUIDANCE.get(
        status, ("unknown_error", False, "Unexpected error. Apologise and offer human support."))
    return {"ok": False, "http_status": status, "error": code, "retryable": retryable, "instructions": instructions}


def get_active_orders(session: Session) -> dict:
    """Active orders (not delivered nor canceled) of the session's customer, with their status."""
    status, body = backend.get_customer_orders(session.store_id, session.customer_id, session.api_token)
    if status != 200:
        return _error(status)

    active = [
        {
            "order_id": o["order_id"],
            "items": [f"{i['qty']}x {i['name']}" for i in o["items"]],
            "status": o["status"],
            "status_label": backend.ORDER_STATUS[o["status"]][0],
            "carrier": o["carrier"],
            "tracking_code": o["tracking_code"],
            "estimated_delivery": o["estimated_delivery"],
            "last_update": o["last_update"],
        }
        for o in body["orders"] if backend.ORDER_STATUS[o["status"]][1]
    ]
    result = {"ok": True, "active_orders": active}
    if not active:
        result["message"] = "The customer has no active orders."
    return result


def recommend_products(session: Session, max_results: int = 3) -> dict:
    """In-stock products similar to what the customer already bought (mock, rule-based).

    Similarity: +1 if the product is in a category the customer bought from, plus the
    share of the product's tags that appear in the customer's purchases. Products already
    bought or out of stock are left out; ties go to the product with more stock.
    """
    status, body = backend.get_customer_orders(session.store_id, session.customer_id, session.api_token)
    if status != 200:
        return _error(status)
    status, catalog = backend.get_catalog(session.store_id, session.api_token)
    if status != 200:
        return _error(status)

    products = {p["sku"]: p for p in catalog["products"]}
    bought = {i["sku"] for o in body["orders"] if o["status"] != "canceled" for i in o["items"]} & products.keys()
    if not bought:
        return {"ok": True, "products": [], "message": "No purchase history to base recommendations on."}

    categories = {products[s]["category"] for s in bought}
    tags = {t for s in bought for t in products[s]["tags"]}

    def score(p: dict) -> float:
        return (p["category"] in categories) + len(tags & set(p["tags"])) / len(p["tags"])

    candidates = [p for p in products.values() if p["sku"] not in bought and p["stock"] > 0 and score(p) > 0]
    candidates.sort(key=lambda p: (score(p), p["stock"]), reverse=True)
    if not candidates:
        return {"ok": True, "products": [], "message": "No similar products in stock right now."}

    try:
        n = min(max(int(max_results), 1), MAX_RECOMMENDATIONS)
    except (TypeError, ValueError):
        n = 3
    return {"ok": True, "products": [
        {
            "name": p["name"],
            "price": p["price"],
            "url": STORE_URL.format(sku=p["sku"].lower()),
            "availability": "últimas unidades" if p["stock"] <= LOW_STOCK else "em estoque",
            **({"units_left": p["stock"]} if p["stock"] <= LOW_STOCK else {}),
        }
        for p in candidates[:n]
    ]}


TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "get_active_orders",
        "description": ("List the customer's active orders (not yet delivered nor canceled) with their status, "
                        "carrier, tracking code and estimated delivery. Use it for questions like 'where is my order?'. "
                        "The customer is already identified by the session: no arguments needed."),
        "parameters": {"type": "object", "properties": {}},
    }},
    {"type": "function", "function": {
        "name": "recommend_products",
        "description": ("Recommend in-stock products similar to what the customer already bought, with price and link. "
                        "The customer is already identified by the session."),
        "parameters": {"type": "object", "properties": {
            "max_results": {"type": "integer", "minimum": 1, "maximum": MAX_RECOMMENDATIONS,
                            "description": ("How many products to return. If the customer asks for a number of "
                                            "products, pass exactly that number (e.g. 'just one suggestion' -> 1, "
                                            "'show me 5' -> 5). Otherwise omit it (default 3).")},
        }},
    }},
]


def make_tools(session: Session) -> tuple[list[dict], dict]:
    """Tool schemas and functions bound to ``session``, ready for the agent loop."""
    functions = {
        "get_active_orders": lambda: get_active_orders(session),
        "recommend_products": lambda max_results=3: recommend_products(session, max_results),
    }
    return TOOL_SCHEMAS, functions


# --- Write tools: cancellation with confirmation, and handoff to a human -------------
#
# cancel_order only *validates*: it never cancels. When the order can be canceled it
# registers a pending action and the agent must ask the customer. confirm_cancellation
# does the cancellation, and a before_tool hook (require_confirmation) only lets it run
# if there is a pending action for that order created in an *earlier* customer turn,
# so the LLM cannot cancel and confirm within the same turn (human-in-the-loop).

ORDER_NOT_FOUND = {"ok": False, "http_status": 404, "error": "order_not_found", "retryable": False,
                   "instructions": ("No order with this id belongs to this customer. Ask the customer to check the "
                                    "order number (format PED-XXXXX). Do not reveal anything about other customers.")}

NOT_CANCELABLE = {
    "shipped": ("The order already left the warehouse and cannot be canceled. Tell the customer they can refuse the "
                "delivery or request a return after receiving it. If they insist on canceling, use transfer_to_human "
                "with reason 'cancellation_denied'."),
    "delivered": ("The order was already delivered and cannot be canceled. Tell the customer they can request a return; "
                  "if they want to start one, use transfer_to_human with reason 'cancellation_denied'."),
    "canceled": "The order is already canceled. Tell the customer no action is needed.",
}


@dataclass
class ConversationState:
    """What the harness remembers between turns of one conversation."""
    turn: int = 0  # incremented by the harness on each customer message
    pending_cancellations: dict[str, int] = field(default_factory=dict)  # order_id -> turn it was requested in
    tickets: list[dict] = field(default_factory=list)  # {ticket_id, queue, estimated_wait}


def _order_summary(order: dict) -> dict:
    return {"order_id": order["order_id"], "items": [f"{i['qty']}x {i['name']}" for i in order["items"]],
            "status_label": backend.ORDER_STATUS[order["status"]][0]}


def cancel_order(session: Session, state: ConversationState, order_id: str) -> dict:
    """Check whether the order can be canceled; if so, register a pending cancellation (does not cancel)."""
    order_id = str(order_id).strip().upper()
    status, body = backend.get_order(session.store_id, session.customer_id, order_id, session.api_token)
    if status == 404 and body.get("error") == "order not found":
        return ORDER_NOT_FOUND
    if status != 200:
        return _error(status)
    order = body["order"]
    if order["status"] not in backend.CANCELABLE:
        kind = "shipped" if order["status"] in backend.SHIPPED else order["status"]
        return {"ok": False, "error": "not_cancelable", "retryable": False, **_order_summary(order),
                "instructions": NOT_CANCELABLE[kind]}
    state.pending_cancellations[order_id] = state.turn
    return {"ok": True, "status": "confirmation_required", **_order_summary(order),
            "instructions": ("Nothing was canceled yet. Show this summary and ask the customer to confirm the "
                             "cancellation. Only after a clear 'yes' in their next message, call confirm_cancellation.")}


def confirm_cancellation(session: Session, state: ConversationState, order_id: str) -> dict:
    """Cancel an order the customer already confirmed (guarded by the require_confirmation hook)."""
    order_id = str(order_id).strip().upper()
    status, body = backend.cancel_order(session.store_id, session.customer_id, order_id, session.api_token)
    state.pending_cancellations.pop(order_id, None)
    if status == 404 and body.get("error") == "order not found":
        return ORDER_NOT_FOUND
    if status == 409:
        return {"ok": False, "error": "not_cancelable", "retryable": False,
                "instructions": "The order changed status and can no longer be canceled. Tell the customer."}
    if status != 200:
        return _error(status)
    return {"ok": True, "status": "canceled", **_order_summary(body["order"])}


def transfer_to_human(session: Session, state: ConversationState, reason: str, summary: str) -> dict:
    """Open a ticket in the helpdesk so a human agent takes over the conversation (one per conversation)."""
    if state.tickets:  # idempotent: calling it again returns the open ticket instead of a duplicate
        ticket = state.tickets[-1]
        return {"ok": True, **ticket, "already_open": True,
                "instructions": "A ticket is already open for this conversation. Remind the customer of it; do not open another."}
    _, ticket = backend.create_ticket(session.store_id, session.customer_id, reason, summary)
    state.tickets.append(ticket)
    return {"ok": True, **ticket,
            "instructions": "Tell the customer a human agent will take over, with the ticket id and estimated wait."}


def require_confirmation(state: ConversationState):
    """``before_tool`` hook: confirm_cancellation only runs for an order the customer was asked about earlier."""
    def hook(name, args, messages):
        if name != "confirm_cancellation":
            return None
        order_id = str(args.get("order_id", "")).strip().upper()
        requested_in = state.pending_cancellations.get(order_id)
        if requested_in is None:
            return ("No cancellation awaiting confirmation for this order. "
                    "Call cancel_order first and ask the customer to confirm.")
        if requested_in >= state.turn:
            return ("The customer has not confirmed yet. Ask them to confirm and wait for their reply "
                    "before calling confirm_cancellation.")
    return hook


ACTION_TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "cancel_order",
        "description": ("Start the cancellation of one of the customer's orders. It does NOT cancel: it checks whether "
                        "the order can be canceled and returns a summary to show the customer for confirmation."),
        "parameters": {"type": "object", "properties": {
            "order_id": {"type": "string", "description": "Order number given by the customer, e.g. PED-58702."},
        }, "required": ["order_id"]},
    }},
    {"type": "function", "function": {
        "name": "confirm_cancellation",
        "description": ("Cancel an order after the customer explicitly confirmed it, in reply to the summary returned "
                        "by cancel_order. Never call it in the same turn as cancel_order."),
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
    }},
    {"type": "function", "function": {
        "name": "transfer_to_human",
        "description": ("Transfer the conversation to a human agent by opening a support ticket. Use it when the customer "
                        "asks for a human, when a tool error says to offer human support, or when a cancellation is "
                        "denied and the customer insists. After it, tell the customer the ticket id and wait time."),
        "parameters": {"type": "object", "properties": {
            "reason": {"type": "string", "enum": list(backend.HELPDESK_QUEUES)},
            "summary": {"type": "string",
                        "description": "One or two sentences for the human agent: what the customer wants and what was tried."},
        }, "required": ["reason", "summary"]},
    }},
]


def make_store_tools(session: Session, state: ConversationState) -> tuple[list[dict], dict]:
    """All tools (read + write), bound to ``session`` and to the conversation ``state``."""
    schemas, functions = make_tools(session)
    functions = {
        **functions,
        "cancel_order": lambda order_id: cancel_order(session, state, order_id),
        "confirm_cancellation": lambda order_id: confirm_cancellation(session, state, order_id),
        "transfer_to_human": lambda reason="other", summary="": transfer_to_human(session, state, reason, summary),
    }
    return schemas + ACTION_TOOL_SCHEMAS, functions
