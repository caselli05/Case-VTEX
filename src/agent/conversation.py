"""Multi-turn conversation with the store agent: keeps the messages and state between turns."""
from __future__ import annotations

from src.agent.loop import AgentResult, limit_failed_retries, run_agent
from src.agent.tools import ConversationState, Session, make_store_tools, require_confirmation

STORE_AGENT_PROMPT = (
    "You are the customer service agent of an online store. Reply in Brazilian Portuguese, briefly and politely. "
    "The customer is already identified: never ask for their id. Use the tools to answer about orders, product "
    "recommendations and cancellations, and only state what the tools returned. If a tool returns an error or "
    "instructions, follow them. Never promise an action you cannot do with your tools: when the customer needs "
    "something outside them, or asks for a person, use transfer_to_human."
)
# Sent when the loop ends without an answer (provider errors, iterations exhausted): never leave the customer without a reply
FALLBACK_ANSWER = "Desculpe, tive um problema técnico para concluir seu atendimento agora. Pode repetir a sua mensagem, por favor?"


class Conversation:
    """One customer talking to the agent: ``send`` runs the agent loop over the whole history."""

    def __init__(self, client, model, session: Session, system_prompt: str = STORE_AGENT_PROMPT, max_iterations: int = 6):
        self.client, self.model, self.max_iterations = client, model, max_iterations
        self.state = ConversationState()
        self.tools, self.functions = make_store_tools(session, self.state)
        before_tool = [limit_failed_retries(), require_confirmation(self.state)]
        self.hooks = {"before_tool": lambda name, args, msgs: next(
            (veto for hook in before_tool if (veto := hook(name, args, msgs))), None)}
        self.messages = [{"role": "system", "content": system_prompt}]

    def send(self, text: str, excerpts: list[str] | None = None, intent: str | None = None) -> AgentResult:
        """``excerpts`` (store FAQ) and ``intent`` (router's class) are added as context to the customer's message."""
        self.state.turn += 1
        content = text
        if intent:
            content += f"\n\n[Detected intent: {intent}]"
        if excerpts:
            content += ("\n\n[Store FAQ excerpts, use them only if relevant]\n" + "\n---\n".join(excerpts))
        self.messages.append({"role": "user", "content": content})
        result = run_agent(self.client, self.model, self.messages, self.tools, self.functions,
                           hooks=self.hooks, max_iterations=self.max_iterations, fallback_answer=FALLBACK_ANSWER)
        self.messages = result.messages
        # The customer saw the answer: keep it as a plain assistant turn for the next message
        self.messages.append({"role": "assistant", "content": result.answer or ""})
        return result
