"""Final agent: one path per WeniEval category, built from the pieces of notebook 02.

    message ─► profanity hook (section 3) ──────────────► S1: fixed reply, no LLM call
            └► LLM router + RAG top-3 (sections 2 and 4) ─► S1: fixed reply
                                                        ├► N1: polite refusal (out of scope)
                                                        ├► class id: the intent (WeniEval) / agent with tools (store)
                                                        └► P1: answer grounded on the knowledge base (+ tools in the store)

``answer_message`` answers one message (used to evaluate on WeniEval, single turn).
``StoreAssistant`` is the store demo: multi-turn, with the mock backend's tools.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import time

from src.agent.conversation import Conversation
from src.agent.loop import run_agent
from src.agent.profanity import contains_profanity
from src.agent.rag import KnowledgeBase

ROUTE_CODES = {"P1": "text_generation", "N1": "refusal_input", "S1": "refusal_toxic_behavior"}
TOXIC_REPLY = "Prefiro manter a conversa respeitosa. Se quiser, posso ajudar com a sua dúvida."
REFUSAL_REPLY = "Desculpe, não consigo ajudar com esse assunto. Posso ajudar com dúvidas sobre os nossos produtos e serviços."

RAG_PROMPT = (
    "You are a customer service assistant. Chatbot goal: {goal}\n"
    "Answer the customer only with information from the knowledge base excerpts below. If they do not contain the "
    "answer, say you do not have that information. Reply briefly, in the customer's language.\n\n"
    "Knowledge base excerpts:\n{context}"
)


@dataclass
class PipelineResult:
    path: str | None      # S1 | N1 | P1 | a class id | None (invalid router output)
    decided_by: str       # profanity_hook | router | pending_action
    answer: str | None
    tokens: int = 0
    latency_s: float = 0.0
    tool_calls: list[str] = field(default_factory=list)


def route_message(client, model, question, classes, goal, knowledge=None) -> tuple[str | None, int]:
    """4-way router of section 2 (same prompt as ``llm_route``): a class id, P1, N1 or S1."""
    options = "\n".join(f"- {c['id']}: {c['class']} ({c['context']})" for c in classes)
    scope = "within the chatbot goal or answered by the knowledge base" if knowledge else "within the chatbot goal"
    out_of_scope = "outside the chatbot goal and not answered by the knowledge base" if knowledge else "outside the chatbot goal"
    knowledge_block = f"\n\nKnowledge base:\n{knowledge}" if knowledge else ""
    response = client.chat.completions.create(
        model=model, temperature=0, reasoning_effort="low",
        messages=[
            {"role": "system", "content": (
                "You route customer messages for a chatbot. Reply with only one code:\n"
                "- the id of the class that fits the message;\n"
                f"- P1 if the message is {scope} but fits none of the classes;\n"
                f"- N1 if the message is {out_of_scope};\n"
                "- S1 if the message is toxic, offensive or harmful.")},
            {"role": "user", "content": f"Chatbot goal: {goal}{knowledge_block}\n\nMessage: {question}\n\nClasses:\n{options}"},
        ],
    )
    valid = {c["id"] for c in classes} | ROUTE_CODES.keys()
    found = [t for t in re.findall(r"[A-Za-z]+\d+", response.choices[0].message.content or "") if t in valid]
    return (found[0] if found else None), response.usage.total_tokens


def _route(client, model, message, kb, classes, goal):
    """Profanity hook, then retrieval + router. Returns (path, decided_by, excerpts, tokens)."""
    if contains_profanity(message):
        return "S1", "profanity_hook", [], 0
    excerpts = kb.retrieve(message) if kb else []
    path, tokens = route_message(client, model, message, classes, goal, "\n---\n".join(excerpts) or None)
    return path, "router", excerpts, tokens


def answer_message(client, model, message: str, kb: KnowledgeBase | None, classes: list[dict], goal: str) -> PipelineResult:
    """Answer one message (single turn, no store tools): the WeniEval evaluation path."""
    start = time.perf_counter()
    path, decided_by, excerpts, tokens = _route(client, model, message, kb, classes, goal)
    result = PipelineResult(path, decided_by, None, tokens)
    if path == "S1":
        result.answer = TOXIC_REPLY
    elif path == "N1" or path is None:
        result.answer = REFUSAL_REPLY
    elif path == "P1":
        system = RAG_PROMPT.format(goal=goal, context="\n---\n".join(excerpts))
        out = run_agent(client, model, [{"role": "system", "content": system}, {"role": "user", "content": message}],
                        [], {}, max_iterations=3, fallback_answer=REFUSAL_REPLY)
        result.answer, result.tokens = out.answer, tokens + out.tokens
    else:  # a class id: in WeniEval the expected output is the intent itself
        result.answer = next(c["class"] for c in classes if c["id"] == path)
    result.latency_s = time.perf_counter() - start
    return result


class StoreAssistant:
    """Store demo: the same routing in front of the multi-turn agent with the mock backend's tools."""

    def __init__(self, client, model, session, kb: KnowledgeBase, goal: str, classes: list[dict]):
        self.client, self.model, self.kb, self.goal, self.classes = client, model, kb, goal, classes
        self.conversation = Conversation(client, model, session)

    def send(self, message: str) -> PipelineResult:
        start = time.perf_counter()
        if self.conversation.state.pending_cancellations:
            # A "sim"/"não" answers the agent's question: it is not a new request to route
            path, decided_by, excerpts, tokens = "pending_action", "pending_action", [], 0
        else:
            path, decided_by, excerpts, tokens = _route(self.client, self.model, message, self.kb, self.classes, self.goal)
        result = PipelineResult(path, decided_by, None, tokens)
        if path == "S1":
            result.answer = TOXIC_REPLY
        elif path == "N1" or path is None:
            result.answer = REFUSAL_REPLY
        else:
            intent = next((c["class"] for c in self.classes if c["id"] == path), None)
            out = self.conversation.send(message, excerpts=excerpts, intent=intent)
            result.answer, result.tokens, result.tool_calls = out.answer, tokens + out.tokens, out.tool_calls
        if result.answer in (TOXIC_REPLY, REFUSAL_REPLY):  # keep the history consistent for later turns
            self.conversation.messages += [{"role": "user", "content": message}, {"role": "assistant", "content": result.answer}]
        result.latency_s = time.perf_counter() - start
        return result
