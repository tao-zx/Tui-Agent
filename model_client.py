"""Send one chat-completion request to an OpenAI-compatible API."""

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from config import AgentConfig


class ModelRequestError(RuntimeError):
    """Raised when the model API request fails or returns an invalid response."""


@dataclass(frozen=True)
class ChatCompletion:
    message: dict[str, Any]
    finish_reason: str | None


def get_completion(
    config: AgentConfig,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> ChatCompletion:
    """Send messages to the API and return its assistant message and stop reason."""
    url = config.base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {"model": config.model, "messages": messages}
    if tools:
        payload["tools"] = tools
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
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
        choice = result["choices"][0]
        message = choice["message"]
        finish_reason = choice.get("finish_reason")
    except (KeyError, IndexError, TypeError):
        raise ModelRequestError("模型服务的响应缺少 assistant 消息") from None

    if not isinstance(message, dict):
        raise ModelRequestError("模型服务返回的 assistant 消息格式无效")
    return ChatCompletion(message=message, finish_reason=finish_reason)


def get_reply(config: AgentConfig, messages: list[dict[str, Any]]) -> str:
    """Send messages and return a text reply when the model does not use tools."""
    completion = get_completion(config, messages)
    content = completion.message.get("content")
    if not isinstance(content, str):
        raise ModelRequestError("模型服务没有返回文本回复")
    return content
