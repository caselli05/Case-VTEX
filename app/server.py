"""Web demo of the store agent: a FastAPI wrapper around ``StoreAssistant`` plus one static page.

Run from the project root:  uvicorn app.server:app   →  http://localhost:8000

Single-user demo: the mock backend keeps its orders in module-level state, shared by every
conversation, so a new conversation resets it and messages are answered one at a time.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import threading
import uuid

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import openai
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

from src.agent import mock_backend
from src.agent.llm import get_llm
from src.agent.pipeline import StoreAssistant
from src.agent.rag import KnowledgeBase
from src.agent.store_demo import DEMO_CUSTOMER_ID, DEMO_STORE_ID, STORE_CLASSES, STORE_FAQ_ID, load_store_faq, session_for
from src.config import HF_CACHE_DIR, ROOT_DIR
from src.data.loading import load_weni_eval
from src.eda.semantic import MODEL_NAME

STATIC_DIR = Path(__file__).parent / "static"
CLASS_NAMES = {c["id"]: c["class"] for c in STORE_CLASSES}
GREETING = ("Olá! Sou o assistente virtual da Loja Demo. Posso ajudar com seus pedidos, cancelamentos, "
            "sugestões de produtos e dúvidas sobre a loja. Como posso ajudar?")

demo: dict = {}                                # set at startup: client, model, kb, goal
conversations: dict[str, StoreAssistant] = {}  # session_id -> assistant
lock = threading.Lock()                        # one message at a time (shared mock state)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_dotenv(ROOT_DIR / ".env")
    client, model = get_llm()
    sbert = SentenceTransformer(MODEL_NAME, cache_folder=str(HF_CACHE_DIR / "models"))
    faq = load_store_faq(load_weni_eval())
    demo.update(client=client.with_options(max_retries=3), model=model,
                kb=KnowledgeBase(faq["content"], sbert), goal=faq["chatbot_goal"])
    yield


app = FastAPI(title="Agente de Atendimento · Case", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class ChatRequest(BaseModel):
    session_id: str
    message: str = Field(min_length=1, max_length=2000)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/session")
def new_session() -> dict:
    """Start a conversation with the demo customer. Resets the mock backend (orders, tickets)."""
    with lock:
        mock_backend.reset_backend()
        conversations.clear()  # the reset invalidates what older conversations saw
        session_id = uuid.uuid4().hex
        conversations[session_id] = StoreAssistant(demo["client"], demo["model"], session_for(DEMO_CUSTOMER_ID),
                                                   demo["kb"], demo["goal"], STORE_CLASSES)
    return {"session_id": session_id, "store_id": DEMO_STORE_ID, "customer_id": DEMO_CUSTOMER_ID,
            "model": demo["model"], "faq_id": STORE_FAQ_ID, "greeting": GREETING}


@app.post("/api/chat")
def chat(request: ChatRequest) -> dict:
    assistant = conversations.get(request.session_id)
    if assistant is None:
        raise HTTPException(404, "Conversa não encontrada. Comece uma nova conversa.")
    with lock:
        try:
            result = assistant.send(request.message.strip())
        except openai.RateLimitError:
            raise HTTPException(429, "O limite de uso do provedor de LLM foi atingido. Tente de novo mais tarde.")
        except openai.APIError as e:
            raise HTTPException(502, f"Erro ao chamar o provedor de LLM: {type(e).__name__}.")
        pending = bool(assistant.conversation.state.pending_cancellations)
    path = result.path
    if path is None:  # the router's output had no valid code: the pipeline answers with the refusal
        label = "saída inválida → recusa"
    else:
        label = f"{path} · {CLASS_NAMES[path]}" if path in CLASS_NAMES else path
    return {
        "answer": result.answer,
        "path": path,
        "path_label": label,
        "decided_by": result.decided_by,
        "tool_calls": result.tool_calls,
        "latency_s": round(result.latency_s, 2),
        "tokens": result.tokens,
        "pending_confirmation": pending,
    }
