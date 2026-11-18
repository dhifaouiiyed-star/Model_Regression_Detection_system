# loading YAML → PromptConfig


from pathlib import Path
import re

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
