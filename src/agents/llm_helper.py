"""Shared LLM helper used by all agents."""

from __future__ import annotations

import json
import httpx
from openai import OpenAI

from src.config import LLM_API_KEY, LLM_MODEL, LLM_BASE_URL, OPENAI_VERIFY_SSL


def _get_client() -> OpenAI:
    """Create an OpenAI-compatible client (works with Groq, OpenAI, etc.)."""
    kwargs: dict = {"api_key": LLM_API_KEY}
    if LLM_BASE_URL:
        kwargs["base_url"] = LLM_BASE_URL
    if not OPENAI_VERIFY_SSL:
        kwargs["http_client"] = httpx.Client(verify=False)
    return OpenAI(**kwargs)


def call_llm(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.3,
    max_tokens: int = 4096,
) -> str:
    """Call the LLM chat-completion API and return the assistant text."""
    client = _get_client()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=temperature,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response.choices[0].message.content or ""


def call_llm_json(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
    max_tokens: int = 4096,
) -> dict:
    """Call the LLM and parse the response as JSON."""
    client = _get_client()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    text = response.choices[0].message.content or "{}"
    return json.loads(text)
