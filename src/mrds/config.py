"""Pipeline settings: mrds.yaml, overridable by environment variables (for Docker/CI)."""

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, SecretStr, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS_FILE = PROJECT_ROOT / "mrds.yaml"


class OllamaSettings(BaseModel):
    base_url: str = "http://localhost:11434"
    timeout_s: float = Field(default=300, gt=0)


class RunnerSettings(BaseModel):
    concurrency: int = Field(default=4, ge=1)
    max_retries: int = Field(default=2, ge=0)
    retry_backoff_s: float = Field(default=1.0, ge=0)


class StorageSettings(BaseModel):
    db_path: Path = Path("results/mrds.sqlite")


class DatasetSettings(BaseModel):
    path: Path = Path("golden/v1.json")


class JudgeSettings(BaseModel):
    enabled: bool = True
    version: str = "v1"


class Thresholds(BaseModel):
    accuracy_warn: float = Field(default=0.03, ge=0)
    accuracy_critical: float = Field(default=0.08, ge=0)
    judge_warn: float = Field(default=0.25, ge=0)
    judge_critical: float = Field(default=0.50, ge=0)
    category_warn: float = Field(default=0.10, ge=0)


class DriftSettings(BaseModel):
    window: int = Field(default=7, ge=2)
    accuracy_drop: float = Field(default=0.02, ge=0)
    judge_drop: float = Field(default=0.15, ge=0)
    min_strict_accuracy: float | None = Field(default=0.80, ge=0, le=1)


class ReportSettings(BaseModel):
    dir: Path = Path("reports")
    history: int = Field(default=20, ge=2)


class SlackSettings(BaseModel):
    enabled: bool = True
    webhook_url: SecretStr | None = None  # env only: SLACK_WEBHOOK_URL

    @property
    def configured(self) -> bool:
        return self.enabled and self.webhook_url is not None


class EmailSettings(BaseModel):
    enabled: bool = True
    host: str = ""
    port: int = 587
    security: Literal["starttls", "ssl", "none"] = "starttls"
    username: str = ""
    password: SecretStr | None = None  # env only: SMTP_PASSWORD
    sender: str = ""
    recipients: list[str] = Field(default_factory=list)
    attach_report: bool = True

    @field_validator("recipients", mode="before")
    @classmethod
    def _split(cls, value):
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value

    @property
    def configured(self) -> bool:
        return self.enabled and bool(self.host) and bool(self.recipients)


class AlertSettings(BaseModel):
    notify_on: list[Literal["pass", "warn", "fail"]] = Field(default_factory=lambda: ["warn", "fail"])
    slack: SlackSettings = Field(default_factory=SlackSettings)
    email: EmailSettings = Field(default_factory=EmailSettings)


class Settings(BaseModel):
    ollama: OllamaSettings = Field(default_factory=OllamaSettings)
    runner: RunnerSettings = Field(default_factory=RunnerSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    dataset: DatasetSettings = Field(default_factory=DatasetSettings)
    judge: JudgeSettings = Field(default_factory=JudgeSettings)
    thresholds: Thresholds = Field(default_factory=Thresholds)
    drift: DriftSettings = Field(default_factory=DriftSettings)
    report: ReportSettings = Field(default_factory=ReportSettings)
    alerts: AlertSettings = Field(default_factory=AlertSettings)

    def resolve(self, path: Path) -> Path:
        """Relative paths in settings are relative to the project root."""
        return path if path.is_absolute() else PROJECT_ROOT / path


# env var -> path in the settings tree
ENV_OVERRIDES: dict[str, tuple[str, ...]] = {
    "OLLAMA_BASE_URL": ("ollama", "base_url"),
    "OLLAMA_TIMEOUT": ("ollama", "timeout_s"),
    "MRDS_CONCURRENCY": ("runner", "concurrency"),
    "MRDS_DB_PATH": ("storage", "db_path"),
    "MRDS_DATASET_PATH": ("dataset", "path"),
    "MRDS_JUDGE_ENABLED": ("judge", "enabled"),
    "MRDS_ACCURACY_WARN": ("thresholds", "accuracy_warn"),
    "MRDS_ACCURACY_CRITICAL": ("thresholds", "accuracy_critical"),
    "MRDS_JUDGE_WARN": ("thresholds", "judge_warn"),
    "MRDS_JUDGE_CRITICAL": ("thresholds", "judge_critical"),
    "MRDS_CATEGORY_WARN": ("thresholds", "category_warn"),
    "MRDS_DRIFT_WINDOW": ("drift", "window"),
    "MRDS_DRIFT_ACCURACY_DROP": ("drift", "accuracy_drop"),
    "MRDS_DRIFT_JUDGE_DROP": ("drift", "judge_drop"),
    "MRDS_DRIFT_MIN_ACCURACY": ("drift", "min_strict_accuracy"),
    "MRDS_REPORT_DIR": ("report", "dir"),
    "SLACK_WEBHOOK_URL": ("alerts", "slack", "webhook_url"),
    "SMTP_HOST": ("alerts", "email", "host"),
    "SMTP_PORT": ("alerts", "email", "port"),
    "SMTP_SECURITY": ("alerts", "email", "security"),
    "SMTP_USERNAME": ("alerts", "email", "username"),
    "SMTP_PASSWORD": ("alerts", "email", "password"),
    "SMTP_FROM": ("alerts", "email", "sender"),
    "ALERT_EMAIL_TO": ("alerts", "email", "recipients"),
}

# Never accepted from the YAML file, which is committed to git.
SECRET_PATHS = [("alerts", "slack", "webhook_url"), ("alerts", "email", "password")]


def _get(data: dict, path: tuple[str, ...]):
    for key in path:
        if not isinstance(data, dict) or key not in data:
            return None
        data = data[key]
    return data


def _set(data: dict, path: tuple[str, ...], value) -> None:
    for key in path[:-1]:
        data = data.setdefault(key, {})
    data[path[-1]] = value


def path_name(path: tuple[str, ...]) -> str:
    var = next(v for v, p in ENV_OVERRIDES.items() if p == path)
    return f"the settings file (use {var})"


def load_settings(
    path: Path = DEFAULT_SETTINGS_FILE,
    env: dict[str, str] | None = None,
) -> Settings:
    """Load settings from YAML (if present), then apply environment overrides."""
    env = os.environ if env is None else env
    data: dict = {}
    if path.exists():
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    for path in SECRET_PATHS:
        if _get(data, path):
            raise ValueError(f"{'.'.join(path)} must come from an environment variable, not {path_name(path)}")

    for var, path in ENV_OVERRIDES.items():
        if var in env and env[var] != "":
            _set(data, path, env[var])  # pydantic coerces the type

    settings = Settings.model_validate(data)
    t = settings.thresholds
    if t.accuracy_warn > t.accuracy_critical or t.judge_warn > t.judge_critical:
        raise ValueError("warn thresholds must not exceed critical thresholds")
    return settings
