"""LLM-as-judge: rates a predicted summary against the reference (1-5)."""

from datetime import datetime
from pathlib import Path

import httpx
import yaml
from pydantic import BaseModel, Field

from mrds.ollama import DEFAULT_BASE_URL, OllamaRequestError, chat

PROJECT_ROOT = Path(__file__).resolve().parents[2]
JUDGE_PROMPTS_DIR = PROJECT_ROOT / "prompts" / "judge"


class JudgeConfig(BaseModel):
    """A versioned judge prompt. Changing it shifts every summary score, so it is versioned like feature prompts."""

    version: str
    created_at: datetime
    model: str
    system_prompt: str
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class JudgeVerdict(BaseModel):
    # `reason` comes first so the model explains before it commits to a number.
    reason: str
    score: int = Field(ge=1, le=5)


class JudgeError(Exception):
    def __init__(self, message: str, raw_output: str | None = None, retryable: bool = False):
        super().__init__(message)
        self.raw_output = raw_output
        self.retryable = retryable


def load_judge_config(version: str = "v1", judge_dir: Path = JUDGE_PROMPTS_DIR) -> JudgeConfig:
    path = judge_dir / f"{version}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    config = JudgeConfig.model_validate(data)
    if config.version != version:
        raise ValueError(f"Judge version mismatch in {path}")
    return config


def build_judge_messages(email: str, reference: str, candidate: str, config: JudgeConfig) -> list[dict[str, str]]:
    user = (
        f"EMAIL:\n<<<\n{email}\n>>>\n\n"
        f"REFERENCE SUMMARY:\n{reference}\n\n"
        f"CANDIDATE SUMMARY:\n{candidate}"
    )
    return [
        {"role": "system", "content": config.system_prompt},
        {"role": "user", "content": user},
    ]


async def judge_summary(
    email: str,
    reference: str,
    candidate: str,
    config: JudgeConfig,
    client: httpx.AsyncClient,
    base_url: str = DEFAULT_BASE_URL,
) -> JudgeVerdict:
    payload = {
        "model": config.model,
        "messages": build_judge_messages(email, reference, candidate, config),
        "format": JudgeVerdict.model_json_schema(),
        "stream": False,
        "options": {"temperature": config.temperature},
    }
    try:
        data = await chat(client, payload, base_url)
    except OllamaRequestError as exc:
        raise JudgeError(str(exc), retryable=True) from exc

    content: str | None = None
    try:
        content = data["message"]["content"]
        return JudgeVerdict.model_validate_json(content)
    except (KeyError, TypeError, ValueError) as exc:
        raise JudgeError(f"Invalid judge response: {exc}", raw_output=content) from exc
