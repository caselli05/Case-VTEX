"""Store demo setup shared by notebook 02 and the web app: session, router classes and the store FAQ."""
from __future__ import annotations

import pandas as pd

from src.agent.mock_backend import STORE_TOKENS
from src.agent.tools import Session

DEMO_STORE_ID = "loja_001"
DEMO_CUSTOMER_ID = "cli_1001"

# A store FAQ from WeniEval (orders, returns, coupons), used as the demo's knowledge base
STORE_FAQ_ID = "67"
STORE_FAQ_LANGUAGE = "pt-br"

STORE_CLASSES = [
    {"id": "A1", "class": "status_pedido", "context": "quando o cliente quer saber onde está o pedido, o prazo ou o código de rastreio"},
    {"id": "A2", "class": "cancelamento", "context": "quando o cliente quer cancelar um pedido"},
    {"id": "A3", "class": "recomendacao", "context": "quando o cliente pede sugestões de produtos"},
    {"id": "A4", "class": "falar_com_atendente", "context": "quando o cliente pede para falar com uma pessoa"},
]


def session_for(customer_id: str, store_id: str = DEMO_STORE_ID, token: str | None = None) -> Session:
    return Session(store_id, customer_id, token or STORE_TOKENS[store_id])


def load_store_faq(df: pd.DataFrame) -> pd.Series:
    """The WeniEval row whose ``content`` is the demo store's FAQ."""
    return df[(df["id"] == STORE_FAQ_ID) & (df["language"] == STORE_FAQ_LANGUAGE)].iloc[0]
