"""Provider-agnostic LLM client.

Groq, Gemini and Anthropic all expose an OpenAI-compatible Chat Completions
endpoint, so a single SDK (``openai``) and a single message/tool-calling format
work for the three. The provider is chosen with ``LLM_PROVIDER`` in ``.env``.

Only free-tier models are allowed by default (see ``is_free_model``). Anthropic
has no free tier, so it needs an explicit opt-in: ``LLM_ALLOW_PAID=true``.
"""
from dataclasses import dataclass
import os

from openai import OpenAI


@dataclass(frozen=True)
class ProviderConfig:
    base_url: str
    api_key_env: str
    default_model: str


PROVIDERS: dict[str, ProviderConfig] = {
    "groq": ProviderConfig(
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
        default_model="openai/gpt-oss-120b",
    ),
    "gemini": ProviderConfig(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key_env="GEMINI_API_KEY",
        # Alias that always points to the current Flash model (free tier)
        default_model="gemini-flash-latest",
    ),
    "anthropic": ProviderConfig(
        base_url="https://api.anthropic.com/v1/",
        api_key_env="ANTHROPIC_API_KEY",
        default_model="claude-sonnet-5-5",
    ),
}

# Groq: chat models on the free plan (checked against /models on 2026-12-01).
GROQ_FREE_MODELS = {"openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"}


def is_free_model(provider: str, model: str) -> bool:
    """Whether ``model`` is on the provider's free tier.

    Free tier only holds while the account/project has no billing attached.
    """
    if provider == "groq":
        return model in GROQ_FREE_MODELS
    if provider == "gemini":
        # Gemini free tier covers Flash / Flash-Lite, never Pro
        return "flash" in model and "pro" not in model
    return False  # anthropic: no free tier


def get_llm(provider: str | None = None, model: str | None = None) -> tuple[OpenAI, str]:
    """Return ``(client, model)`` for the selected provider.

    Resolution order: explicit argument > ``LLM_PROVIDER`` / ``LLM_MODEL`` env vars > defaults.
    """
    provider = (provider or os.getenv("LLM_PROVIDER") or "groq").lower()
    if provider not in PROVIDERS:
        raise ValueError(f"LLM_PROVIDER inválido: {provider!r}. Opções: {list(PROVIDERS)}")
    cfg = PROVIDERS[provider]
    model = model or os.getenv("LLM_MODEL") or cfg.default_model

    allow_paid = os.getenv("LLM_ALLOW_PAID", "false").lower() == "true"
    if not allow_paid and not is_free_model(provider, model):
        raise ValueError(
            f"Modelo {model!r} ({provider}) não está na lista gratuita. "
            "Use um modelo gratuito ou defina LLM_ALLOW_PAID=true no .env."
        )

    api_key = os.getenv(cfg.api_key_env)
    if not api_key:
        raise EnvironmentError(f"Defina {cfg.api_key_env} no arquivo .env (veja .env.example)")

    client = OpenAI(api_key=api_key, base_url=cfg.base_url)
    return client, model
