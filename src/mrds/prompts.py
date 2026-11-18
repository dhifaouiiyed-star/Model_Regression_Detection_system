# loading YAML → PromptConfig


import hashlib
import json
import re
from pathlib import Path

import yaml

from mrds.schemas import PromptConfig


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROMPTS_DIR = PROJECT_ROOT / "prompts"


def load_prompt_config(path: Path) -> PromptConfig:
    """Load and validate a YAML prompt configuration."""

    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid prompt configuration: {path}")

    return PromptConfig.model_validate(data)


def prompt_hash(config: PromptConfig) -> str:
    """SHA-256 of everything that affects model behavior.

    version and created_at are excluded on purpose: the hash catches a prompt
    whose content changed while its version label stayed the same.
    """
    content = config.model_dump(mode="json", exclude={"version", "created_at"})
    canonical = json.dumps(content, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def resolve_prompt(spec: str, prompts_dir: Path = PROMPTS_DIR) -> PromptConfig:
    """'current', a version like 'v2', or a path to a YAML file."""
    if spec == "current":
        return load_current_prompt(prompts_dir)
    if re.fullmatch(r"v\d+", spec):
        return load_prompt_config(prompts_dir / f"{spec}.yaml")
    return load_prompt_config(Path(spec))


def load_current_prompt(
    prompts_dir: Path = PROMPTS_DIR,
) -> PromptConfig:
    """Load the prompt version specified by the current pointer."""

    current_file = prompts_dir / "current"

    if not current_file.exists():
        raise FileNotFoundError("Current prompt pointer not found")

    version = current_file.read_text(
        encoding="utf-8"
    ).strip()

    if not re.fullmatch(r"v\d+", version):
        raise ValueError(f"Invalid prompt version: {version}")

    prompt_file = prompts_dir / f"{version}.yaml"

    if not prompt_file.exists():
        raise FileNotFoundError(
            f"Prompt file not found: {prompt_file}"
        )

    config = load_prompt_config(prompt_file)

    if config.version != version:
        raise ValueError("Prompt version mismatch")

    return config
