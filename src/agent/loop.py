"""Agent loop with hooks (final version of the loop built in section 1 of notebook 02).

Differences from ``run_agent_with_hooks`` in the notebook:
- provider errors (Groq ``tool_use_failed`` / ``output_parse_failed``, per-minute rate
  limits) are retried *without* spending an iteration, with their own limit;
- ``before_tool`` hooks also receive the message history, so a hook can look at what
  the tools already returned (e.g. ``limit_failed_retries``);
- malformed tool arguments and tool exceptions go back to the LLM as errors instead
  of crashing the loop.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
import time

import openai

FINISH_TOOL = {"type": "function", "function": {
    "name": "finish",
    "description": "Always use this tool to reply to the customer (including greetings), passing the final answer. Call it once the task is done.",
    "parameters": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]},
}}

# Groq rejects a generation whose tool call it could not parse; asking again usually works.
RETRYABLE_PROVIDER_ERRORS = {"tool_use_failed", "output_parse_failed"}
PARSE_ERROR_NOTE = {"role": "user", "content": (
    "Your previous reply could not be parsed. Call exactly one of the available tools by its exact name, "
    "with valid JSON arguments. To reply to the customer, call finish with {\"answer\": \"...\"}.")}


@dataclass
class AgentResult:
    answer: str | None
    messages: list[dict]
    status: str  # finished | blocked | max_iterations | provider_errors
    iterations: int = 0
    provider_retries: int = 0
    tokens: int = 0
    tool_calls: list[str] = field(default_factory=list)


def _rate_limit_wait(error: openai.RateLimitError) -> float:
    """Seconds to wait before retrying a per-minute rate limit (Groq says 'try again in 1.5s')."""
    match = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", str(error))
    return (int(match.group(1) or 0) * 60 + float(match.group(2)) + 0.5) if match else 10.0


def _tool_message(call_id: str, result) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": json.dumps(result, ensure_ascii=False, default=str)}


def run_agent(client, model, messages, tools, tool_functions, hooks=None,
              max_iterations=5, max_provider_retries=3, fallback_answer=None, **completion_kwargs) -> AgentResult:
    """Run the agent until it calls ``finish`` or ``max_iterations`` LLM turns are spent.

    If it ends without an answer, ``fallback_answer`` is returned instead (``status`` still says why).

    hooks (all optional; returning ``None`` means "go on"):
    - ``on_user_message(text)``: a string is returned as the answer, without calling the LLM;
    - ``before_tool(name, args, messages)``: a string vetoes the call and goes back to the LLM as the tool's error.
    """
    hooks = hooks or {}
    messages = list(messages)
    result = AgentResult(answer=None, messages=messages, status="max_iterations")

    if (on_user := hooks.get("on_user_message")) and (blocked := on_user(messages[-1]["content"])):
        result.answer, result.status = blocked, "blocked"
        return result

    while result.iterations < max_iterations:
        # Resending the same request after a parse error tends to fail the same way, so from the
        # 2nd retry on, a temporary note (not kept in the history) asks for a well-formed call.
        request = messages + [PARSE_ERROR_NOTE] if result.provider_retries else messages
        try:
            response = client.chat.completions.create(
                model=model, messages=request, tools=tools + [FINISH_TOOL], **completion_kwargs)
        except (openai.BadRequestError, openai.RateLimitError) as e:
            if isinstance(e, openai.RateLimitError) and "per day" in str(e):
                raise
            if isinstance(e, openai.BadRequestError) and e.code not in RETRYABLE_PROVIDER_ERRORS:
                raise
            result.provider_retries += 1
            if result.provider_retries > max_provider_retries:
                result.status = "provider_errors"
                result.answer = fallback_answer
                return result
            if isinstance(e, openai.RateLimitError):
                time.sleep(_rate_limit_wait(e))
            continue  # a provider error does not spend an iteration

        result.iterations += 1
        result.tokens += response.usage.total_tokens if response.usage else 0
        msg = response.choices[0].message

        if not msg.tool_calls:
            messages.append({"role": "assistant", "content": msg.content or ""})
            messages.append({"role": "user", "content": "Reply to the customer by calling the finish tool."})
            continue

        messages.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [call.model_dump() for call in msg.tool_calls]})
        answer = None
        for call in msg.tool_calls:
            name = call.function.name
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                messages.append(_tool_message(call.id, {"error": "arguments are not valid JSON"}))
                continue
            if name == "finish":
                answer = args.get("answer")
                messages.append(_tool_message(call.id, {"ok": True}))
                continue
            result.tool_calls.append(name)
            if name not in tool_functions:
                output = {"error": f"unknown tool: {name}"}
            elif (before := hooks.get("before_tool")) and (veto := before(name, args, messages)):
                output = {"error": veto}
            else:
                try:
                    output = tool_functions[name](**args)
                except Exception as e:  # a bad argument must not crash the conversation
                    output = {"error": f"{type(e).__name__}: {e}"}
            messages.append(_tool_message(call.id, output))

        if answer is not None:
            result.answer, result.status = answer, "finished"
            return result

    result.answer = fallback_answer
    return result


def limit_failed_retries(max_retryable_failures=2, max_other_failures=1):
    """``before_tool`` hook: stop calling a tool that already failed too often in this conversation.

    The error ``instructions`` say "try once more", but the LLM does not always obey.
    Here the limit is deterministic: by default a tool with a retryable error (429/500/503)
    may fail twice (first call + one retry), and a non-retryable one (401/403/404) once.
    """
    def hook(name, args, messages):
        call_names = {c["id"]: c["function"]["name"] for m in messages for c in m.get("tool_calls") or []}
        retryable = other = 0
        for m in messages:
            if m.get("role") != "tool" or call_names.get(m["tool_call_id"]) != name:
                continue
            try:
                out = json.loads(m["content"])
            except json.JSONDecodeError:
                continue
            if isinstance(out, dict) and out.get("ok") is False:
                if out.get("retryable"):
                    retryable += 1
                else:
                    other += 1
        if retryable >= max_retryable_failures or other >= max_other_failures:
            return (f"{name} already failed {retryable + other} time(s) in this conversation; do not call it again. "
                    "Follow the instructions of the last error to answer the customer.")
    return hook
