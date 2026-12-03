"""Mock e-commerce backend (order management + catalog) used by the agent's tools.

Stands in for real HTTP APIs: every endpoint returns ``(status_code, body)``, as a
REST call would, including the error cases the agent has to handle. All ids,
tokens, orders and products are invented.
"""
from __future__ import annotations

from copy import deepcopy

# One API token per store. A token from another store gets 403; an unknown one gets 401.
STORE_TOKENS = {"loja_001": "tok_live_loja_001", "loja_002": "tok_live_loja_002"}

# Customers that make the backend fail on purpose, to exercise the error handling.
FAULTY_CUSTOMERS = {"cli_429": 429, "cli_500": 500, "cli_503": 503}

ERROR_MESSAGES = {
    401: "invalid or expired token",
    403: "token not allowed for this store",
    404: "customer not found",
    429: "too many requests",
    500: "internal server error",
    503: "service unavailable",
}

# status code -> (label shown to the customer, is the order still active?)
ORDER_STATUS = {
    "payment_pending": ("Aguardando pagamento", True),
    "payment_approved": ("Pagamento aprovado", True),
    "picking": ("Em separação", True),
    "in_transit": ("Em trânsito", True),
    "out_for_delivery": ("Saiu para entrega", True),
    "delivery_failed": ("Tentativa de entrega sem sucesso", True),
    "delivered": ("Entregue", False),
    "canceled": ("Cancelado", False),
}

CATALOG = {
    "loja_001": [
        {"sku": "TEN-001", "name": "Tênis de corrida Leve 3", "category": "calcados", "tags": ["corrida", "amortecimento", "esporte"], "price": 399.90, "stock": 12},
        {"sku": "TEN-002", "name": "Tênis de corrida Pro Carbon", "category": "calcados", "tags": ["corrida", "performance", "esporte"], "price": 899.90, "stock": 2},
        {"sku": "TEN-003", "name": "Tênis trail Montanha", "category": "calcados", "tags": ["trilha", "corrida", "esporte"], "price": 549.90, "stock": 0},
        {"sku": "TEN-004", "name": "Tênis casual Urbano", "category": "calcados", "tags": ["casual", "dia a dia"], "price": 299.90, "stock": 20},
        {"sku": "MEI-001", "name": "Meia de compressão (par)", "category": "acessorios", "tags": ["corrida", "compressao", "esporte"], "price": 59.90, "stock": 40},
        {"sku": "MEI-002", "name": "Meia cano curto kit 3 pares", "category": "acessorios", "tags": ["esporte", "dia a dia"], "price": 49.90, "stock": 3},
        {"sku": "GAR-001", "name": "Garrafa térmica 750 ml", "category": "acessorios", "tags": ["hidratacao", "esporte"], "price": 89.90, "stock": 15},
        {"sku": "REL-001", "name": "Relógio GPS Pace", "category": "eletronicos", "tags": ["corrida", "gps", "esporte"], "price": 1299.90, "stock": 1},
        {"sku": "CAM-001", "name": "Camiseta dry-fit", "category": "vestuario", "tags": ["corrida", "esporte", "respiravel"], "price": 79.90, "stock": 25},
        {"sku": "CAM-002", "name": "Camiseta algodão básica", "category": "vestuario", "tags": ["casual", "dia a dia"], "price": 49.90, "stock": 0},
        {"sku": "BER-001", "name": "Bermuda de corrida com bolso", "category": "vestuario", "tags": ["corrida", "esporte"], "price": 119.90, "stock": 8},
        {"sku": "JAQ-001", "name": "Jaqueta corta-vento", "category": "vestuario", "tags": ["corrida", "chuva", "esporte"], "price": 249.90, "stock": 4},
    ],
    "loja_002": [
        {"sku": "LIV-001", "name": "Livro: Introdução à Estatística", "category": "livros", "tags": ["estatistica", "dados"], "price": 89.90, "stock": 5},
        {"sku": "LIV-002", "name": "Livro: Aprendizado de Máquina na Prática", "category": "livros", "tags": ["dados", "machine learning"], "price": 129.90, "stock": 0},
    ],
}

ORDERS = {
    "loja_001": {
        # Several active orders in different stages, plus finished ones.
        "cli_1001": [
            {"order_id": "PED-58231", "created_at": "2026-11-25", "status": "in_transit",
             "items": [{"sku": "TEN-001", "name": "Tênis de corrida Leve 3", "qty": 1}],
             "carrier": "Transportadora Rápida", "tracking_code": "BR123456789", "estimated_delivery": "2026-12-04", "last_update": "2026-12-01 18:40"},
            {"order_id": "PED-58610", "created_at": "2026-11-30", "status": "out_for_delivery",
             "items": [{"sku": "MEI-001", "name": "Meia de compressão (par)", "qty": 2}],
             "carrier": "Correios", "tracking_code": "QB987654321BR", "estimated_delivery": "2026-12-02", "last_update": "2026-12-02 08:15"},
            {"order_id": "PED-58702", "created_at": "2026-12-01", "status": "payment_pending",
             "items": [{"sku": "GAR-001", "name": "Garrafa térmica 750 ml", "qty": 1}],
             "carrier": None, "tracking_code": None, "estimated_delivery": None, "last_update": "2026-12-01 21:02"},
            {"order_id": "PED-57100", "created_at": "2026-10-10", "status": "delivered",
             "items": [{"sku": "CAM-001", "name": "Camiseta dry-fit", "qty": 1}],
             "carrier": "Correios", "tracking_code": "QB111222333BR", "estimated_delivery": "2026-10-16", "last_update": "2026-10-15 14:20"},
        ],
        # A failed delivery attempt and an order still being picked.
        "cli_1002": [
            {"order_id": "PED-58400", "created_at": "2026-11-27", "status": "delivery_failed",
             "items": [{"sku": "JAQ-001", "name": "Jaqueta corta-vento", "qty": 1}],
             "carrier": "Transportadora Rápida", "tracking_code": "BR555666777", "estimated_delivery": "2026-12-01", "last_update": "2026-12-01 16:05"},
            {"order_id": "PED-58690", "created_at": "2026-12-01", "status": "picking",
             "items": [{"sku": "CAM-002", "name": "Camiseta algodão básica", "qty": 2}],
             "carrier": None, "tracking_code": None, "estimated_delivery": "2026-12-08", "last_update": "2026-12-02 09:30"},
        ],
        # Only finished orders: nothing active.
        "cli_1003": [
            {"order_id": "PED-56000", "created_at": "2026-09-01", "status": "delivered",
             "items": [{"sku": "TEN-004", "name": "Tênis casual Urbano", "qty": 1}],
             "carrier": "Correios", "tracking_code": "QB444555666BR", "estimated_delivery": "2026-09-08", "last_update": "2026-09-07 11:00"},
            {"order_id": "PED-56500", "created_at": "2026-09-20", "status": "canceled",
             "items": [{"sku": "REL-001", "name": "Relógio GPS Pace", "qty": 1}],
             "carrier": None, "tracking_code": None, "estimated_delivery": None, "last_update": "2026-09-20 10:12"},
        ],
        # Registered customer who never bought anything.
        "cli_1004": [],
    },
    "loja_002": {
        "cli_2001": [
            {"order_id": "PED-90001", "created_at": "2026-11-29", "status": "payment_approved",
             "items": [{"sku": "LIV-001", "name": "Livro: Introdução à Estatística", "qty": 1}],
             "carrier": None, "tracking_code": None, "estimated_delivery": "2026-12-06", "last_update": "2026-11-29 12:00"},
        ],
    },
}


def _check_access(store_id: str, token: str, customer_id: str | None = None) -> tuple[int, dict] | None:
    """The checks a real API runs before answering: auth, then simulated failures."""
    if token not in STORE_TOKENS.values():
        return 401, {"error": ERROR_MESSAGES[401]}
    if STORE_TOKENS.get(store_id) != token:
        return 403, {"error": ERROR_MESSAGES[403]}
    if customer_id in FAULTY_CUSTOMERS:
        code = FAULTY_CUSTOMERS[customer_id]
        return code, {"error": ERROR_MESSAGES[code]}
    return None


def get_customer_orders(store_id: str, customer_id: str, token: str) -> tuple[int, dict]:
    """GET /stores/{store_id}/customers/{customer_id}/orders"""
    if failure := _check_access(store_id, token, customer_id):
        return failure
    if customer_id not in ORDERS.get(store_id, {}):
        return 404, {"error": ERROR_MESSAGES[404]}
    return 200, {"orders": deepcopy(ORDERS[store_id][customer_id])}


def get_catalog(store_id: str, token: str) -> tuple[int, dict]:
    """GET /stores/{store_id}/products"""
    if failure := _check_access(store_id, token):
        return failure
    return 200, {"products": deepcopy(CATALOG.get(store_id, []))}


# --- Write endpoints (cancellation) and helpdesk -------------------------------------

CANCELABLE = {"payment_pending", "payment_approved", "picking"}
SHIPPED = {"in_transit", "out_for_delivery", "delivery_failed"}

# Helpdesk queues: reason given by the agent -> (queue, estimated wait)
HELPDESK_QUEUES = {
    "customer_request": ("atendimento_geral", "cerca de 10 minutos"),
    "backend_error": ("suporte_tecnico", "cerca de 30 minutos"),
    "cancellation_denied": ("pedidos", "cerca de 15 minutos"),
    "other": ("atendimento_geral", "cerca de 10 minutos"),
}

_INITIAL_ORDERS = deepcopy(ORDERS)
TICKETS: list[dict] = []


def reset_backend() -> None:
    """Restore the initial orders and clear tickets, so one test does not leak into the next."""
    ORDERS.clear()
    ORDERS.update(deepcopy(_INITIAL_ORDERS))
    TICKETS.clear()


def _find_order(store_id: str, customer_id: str, order_id: str) -> dict | None:
    """Only the session's own orders: another customer's order id is 'not found' (no IDOR)."""
    return next((o for o in ORDERS.get(store_id, {}).get(customer_id, []) if o["order_id"] == order_id), None)


def get_order(store_id: str, customer_id: str, order_id: str, token: str) -> tuple[int, dict]:
    """GET /stores/{store_id}/customers/{customer_id}/orders/{order_id}"""
    if failure := _check_access(store_id, token, customer_id):
        return failure
    order = _find_order(store_id, customer_id, order_id)
    if order is None:
        return 404, {"error": "order not found"}
    return 200, {"order": deepcopy(order)}


def cancel_order(store_id: str, customer_id: str, order_id: str, token: str) -> tuple[int, dict]:
    """POST /stores/{store_id}/customers/{customer_id}/orders/{order_id}/cancel"""
    if failure := _check_access(store_id, token, customer_id):
        return failure
    order = _find_order(store_id, customer_id, order_id)
    if order is None:
        return 404, {"error": "order not found"}
    if order["status"] not in CANCELABLE:
        return 409, {"error": "order cannot be canceled", "status": order["status"]}
    order["status"] = "canceled"
    order["last_update"] = "2026-12-02 12:00"  # fixed clock: the mock stays deterministic
    return 200, {"order": deepcopy(order)}


def create_ticket(store_id: str, customer_id: str, reason: str, summary: str) -> tuple[int, dict]:
    """POST /helpdesk/tickets. A separate system: it works even when the store API is failing."""
    queue, wait = HELPDESK_QUEUES.get(reason, HELPDESK_QUEUES["other"])
    ticket = {"ticket_id": f"TCK-{len(TICKETS) + 1:04d}", "queue": queue, "estimated_wait": wait,
              "store_id": store_id, "customer_id": customer_id, "reason": reason, "summary": summary}
    TICKETS.append(ticket)
    return 201, {k: ticket[k] for k in ("ticket_id", "queue", "estimated_wait")}
