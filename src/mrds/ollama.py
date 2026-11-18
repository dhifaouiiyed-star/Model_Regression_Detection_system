"""Minimal Ollama chat call shared by the classifier and the judge."""

import os

import httpx

DEFAULT_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


class OllamaRequestError(Exception):
    """Network/HTTP failure or a non-JSON body. Safe to retry."""


async def chat(client: httpx.AsyncClient, payload: dict, base_url: str = DEFAULT_BASE_URL) -> dict:
    """POST /api/chat and return the decoded JSON body."""
    try:
        response = await client.post(f"{base_url.rstrip('/')}/api/chat", json=payload)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPError as exc:
        raise OllamaRequestError(f"Ollama request failed: {exc!r}") from exc
    except ValueError as exc:
        raise OllamaRequestError(f"Ollama returned invalid JSON: {exc}") from exc


def ns_to_ms(value: int | None) -> float | None:
    return value / 1_000_000 if value is not None else None
