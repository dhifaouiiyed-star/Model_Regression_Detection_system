"""The LLM feature under test: a customer support email classifier."""

import os
import time

import httpx

from mrds.ollama import DEFAULT_BASE_URL, OllamaRequestError, chat, ns_to_ms
from mrds.schemas import (
    ClassificationMetadata,
    ClassificationResponse,
    ClassificationResult,
    PromptConfig,
)

OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "120"))


class ClassificationError(Exception):
    """Raised when classification fails.

    raw_output holds what the model returned, if anything, so the eval
    engine can record a failed case and show it in reports.
    retryable is True for network/HTTP failures, False for bad model output
    (retrying bad output until it passes would hide real failures).
    """

    def __init__(self, message: str, raw_output: str | None = None, retryable: bool = False):
        super().__init__(message)
        self.raw_output = raw_output
        self.retryable = retryable


def build_messages(email: str, config: PromptConfig) -> list[dict[str, str]]:
    """Build the chat messages: system prompt, few-shot pairs, then the email."""

    messages = [{"role": "system", "content": config.system_prompt}]

    for example in config.few_shot_examples:
        messages.append({"role": "user", "content": example.input})
        messages.append(
            {
                "role": "assistant",
                "content": example.expected_output().model_dump_json(),
            }
        )

    messages.append({"role": "user", "content": email})
    return messages


async def classify(
    email: str,
    config: PromptConfig,
    client: httpx.AsyncClient | None = None,
    base_url: str = DEFAULT_BASE_URL,
) -> ClassificationResponse:
    """Classify an email using Ollama.

    Pass a shared client when classifying many emails, so connections are reused.
    """

    if not email.strip():
        raise ValueError("Email cannot be empty")

    payload = {
        "model": config.model,
        "messages": build_messages(email, config),
        "format": ClassificationResult.model_json_schema(),
        "stream": False,
        "options": {"temperature": config.temperature},
    }

    owns_client = client is None
    if owns_client:
        client = httpx.AsyncClient(timeout=OLLAMA_TIMEOUT)

    start_time = time.perf_counter()
    try:
        data = await chat(client, payload, base_url)
    except OllamaRequestError as exc:
        raise ClassificationError(str(exc), retryable=True) from exc
    finally:
        if owns_client:
            await client.aclose()
    latency_ms = (time.perf_counter() - start_time) * 1000

    content: str | None = None
    try:
        content = data["message"]["content"]
        result = ClassificationResult.model_validate_json(content)
    except (KeyError, TypeError, ValueError) as exc:
        raise ClassificationError(
            f"Invalid model response: {exc}", raw_output=content
        ) from exc

    metadata = ClassificationMetadata(
        model=config.model,
        prompt_version=config.version,
        latency_ms=latency_ms,
        prompt_tokens=data.get("prompt_eval_count"),
        completion_tokens=data.get("eval_count"),
        total_duration_ms=ns_to_ms(data.get("total_duration")),
        compute_ms=(
            ns_to_ms(data["prompt_eval_duration"] + data["eval_duration"])
            if data.get("prompt_eval_duration") is not None and data.get("eval_duration") is not None
            else None
        ),
    )

    return ClassificationResponse(result=result, metadata=metadata, raw_output=content)
