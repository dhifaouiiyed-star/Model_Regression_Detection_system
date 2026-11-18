import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from mrds.classifier import ClassificationError, build_messages, classify
from mrds.prompts import load_current_prompt, load_prompt_config
from mrds.schemas import Category, PromptConfig

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"


def test_current_pointer_loads_v1():
    config = load_current_prompt()
    assert config.version == "v1"
    assert config.few_shot_examples


def test_created_at_is_required(tmp_path):
    bad = tmp_path / "v9.yaml"
    bad.write_text("version: v9\nmodel: m\nsystem_prompt: s\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_prompt_config(bad)


def test_pointer_version_mismatch(tmp_path):
    (tmp_path / "current").write_text("v2\n", encoding="utf-8")
    (tmp_path / "v2.yaml").write_text(
        (PROMPTS_DIR / "v1.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="mismatch"):
        load_current_prompt(tmp_path)


def test_few_shot_answers_match_output_schema():
    config = load_current_prompt()
    messages = build_messages("hello", config)
    answers = [m for m in messages if m["role"] == "assistant"]
    assert len(answers) == len(config.few_shot_examples)
    for answer in answers:
        assert set(json.loads(answer["content"])) == {"category", "summary"}
    assert messages[-1] == {"role": "user", "content": "hello"}


def _config() -> PromptConfig:
    return load_current_prompt()


async def test_invalid_model_output_keeps_raw_output():
    def handler(request):
        return httpx.Response(200, json={"message": {"content": "not json"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ClassificationError) as info:
            await classify("I was charged twice", _config(), client=client)
    assert info.value.raw_output == "not json"


async def test_missing_token_counts_are_none():
    content = json.dumps({"category": "billing", "summary": "Charged twice."})

    def handler(request):
        return httpx.Response(200, json={"message": {"content": content}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        response = await classify("I was charged twice", _config(), client=client)
    assert response.result.category is Category.BILLING
    assert response.metadata.prompt_tokens is None
    assert response.metadata.total_duration_ms is None


async def test_empty_email_rejected():
    with pytest.raises(ValueError):
        await classify("   ", _config())


@pytest.mark.integration
async def test_end_to_end_against_ollama():
    response = await classify("I was charged twice this month", _config())
    assert response.result.category is Category.BILLING
    assert response.metadata.prompt_tokens
    assert response.metadata.latency_ms > 0
