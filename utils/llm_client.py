"""OpenRouter LLM client wrapper.

OpenRouter exposes an OpenAI-compatible API, so we reuse the official ``openai``
SDK with a custom ``base_url``. All chat completions and embeddings route
through here. API calls are wrapped with ``tenacity`` for resilient retries
(3 attempts, exponential backoff).
"""

from __future__ import annotations

from typing import List, Optional

from openai import OpenAI
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

_client: Optional[OpenAI] = None

# Retry policy reused by every outbound API call in this module.
_RETRY = dict(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type(Exception),
    before_sleep=before_sleep_log(logger, 30),  # logging.WARNING == 30
)


def get_llm_client() -> OpenAI:
    """Return a singleton OpenAI client pointed at OpenRouter."""
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
            default_headers={
                "HTTP-Referer": "https://research-swarm.local",
                "X-Title": "Research Swarm",
            },
        )
    return _client


@retry(**_RETRY)
def chat_completion(
    messages: list,
    model: Optional[str] = None,
    max_tokens: int = 2000,
    temperature: float = 0.2,
) -> str:
    """Run a chat completion and return the assistant's text content."""
    client = get_llm_client()
    model = model or settings.openrouter_model
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return response.choices[0].message.content or ""
    except Exception as e:  # noqa: BLE001 - logged then re-raised for tenacity
        logger.error(f"LLM call failed: {e}")
        raise


@retry(**_RETRY)
def get_embedding(text: str) -> List[float]:
    """Generate an embedding vector for ``text`` via OpenRouter.

    Note: not all OpenRouter accounts/models expose the embeddings endpoint.
    Callers should prefer :func:`utils.embeddings.get_embedding`, which adds a
    deterministic local fallback so the pipeline never hard-fails.
    """
    client = get_llm_client()
    response = client.embeddings.create(
        model=settings.openrouter_embed_model,
        input=text[:8000],  # truncate to a safe limit
    )
    return response.data[0].embedding
