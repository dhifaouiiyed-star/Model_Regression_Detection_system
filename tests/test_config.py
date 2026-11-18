from pathlib import Path

import pytest

from mrds.config import load_settings
from mrds.prompts import load_current_prompt, prompt_hash


def test_project_settings_load():
    s = load_settings()
    assert s.thresholds.accuracy_warn == 0.03
    assert s.thresholds.accuracy_critical == 0.08


def test_env_overrides_yaml():
    s = load_settings(env={"MRDS_ACCURACY_WARN": "0.05", "MRDS_CONCURRENCY": "8",
                           "MRDS_JUDGE_ENABLED": "false", "OLLAMA_BASE_URL": "http://ollama:11434"})
    assert s.thresholds.accuracy_warn == 0.05
    assert s.runner.concurrency == 8
    assert s.judge.enabled is False
    assert s.ollama.base_url == "http://ollama:11434"


def test_missing_file_uses_defaults(tmp_path):
    s = load_settings(tmp_path / "nope.yaml", env={})
    assert s.thresholds.accuracy_critical == 0.08


def test_warn_above_critical_rejected():
    with pytest.raises(ValueError):
        load_settings(env={"MRDS_ACCURACY_WARN": "0.2"})


def test_prompt_hash_ignores_label_but_not_content():
    config = load_current_prompt()
    relabelled = config.model_copy(update={"version": "v99"})
    edited = config.model_copy(update={"system_prompt": config.system_prompt + " "})
    assert prompt_hash(relabelled) == prompt_hash(config)
    assert prompt_hash(edited) != prompt_hash(config)
