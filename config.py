"""Read the model API settings from environment variables."""

import os
from dataclasses import dataclass
from typing import Mapping


class ConfigurationError(ValueError):
    """Raised when required model API settings are missing."""


@dataclass(frozen=True)
class AgentConfig:
    base_url: str
    api_key: str
    model: str


def load_config(environ: Mapping[str, str] | None = None) -> AgentConfig:
    """Load the API address, key, and model name from the environment."""
    values = os.environ if environ is None else environ
    required = {
        "OPENAI_BASE_URL": "API 地址",
        "OPENAI_API_KEY": "API 密钥",
        "OPENAI_MODEL": "模型名",
    }
    missing = [label for name, label in required.items() if not values.get(name, "").strip()]
    if missing:
        missing_text = "、".join(missing)
        raise ConfigurationError(
            f"缺少{missing_text}。请设置 OPENAI_BASE_URL、OPENAI_API_KEY 和 OPENAI_MODEL。"
        )

    return AgentConfig(
        base_url=values["OPENAI_BASE_URL"].strip().rstrip("/"),
        api_key=values["OPENAI_API_KEY"].strip(),
        model=values["OPENAI_MODEL"].strip(),
    )
