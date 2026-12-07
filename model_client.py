"""Send one chat-completion request to an OpenAI-compatible API."""

import json
import urllib.error
import urllib.request
from typing import Any

from config import AgentConfig


class ModelRequestError(RuntimeError):
    """Raised when the model API request fails or returns an invalid response."""


def get_reply(config: AgentConfig, messages: list[dict[str, str]]) -> str:
    """Send the conversation messages and return the model's text reply."""
    url = config.base_url.rstrip("/") + "/chat/completions"
    body = json.dumps(
        {"model": config.model, "messages": messages},
        ensure_ascii=False,
    ).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            result: Any = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raise ModelRequestError(f"模型服务返回 HTTP {error.code}") from None
    except (urllib.error.URLError, TimeoutError) as error:
        raise ModelRequestError(f"连接模型服务失败：{error}") from None
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ModelRequestError("模型服务返回的内容不是有效 JSON") from None

    try:
        content = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise ModelRequestError("模型服务的响应缺少回复内容") from None

    if not isinstance(content, str):
        raise ModelRequestError("模型服务没有返回文本回复")
    return content
