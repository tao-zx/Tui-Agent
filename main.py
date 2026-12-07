"""Run a multi-turn terminal chat with the configured model."""

import sys

from config import ConfigurationError, load_config
from model_client import ModelRequestError, get_reply


def main() -> int:
    try:
        config = load_config()
    except ConfigurationError as error:
        print(f"配置错误：{error}", file=sys.stderr)
        return 1

    messages: list[dict[str, str]] = []
    while True:
        try:
            user_text = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            return 0

        if user_text == "/exit":
            print("已退出。")
            return 0
        if not user_text:
            print("请输入一条消息。", file=sys.stderr)
            continue

        messages.append({"role": "user", "content": user_text})
        try:
            reply = get_reply(config, messages.copy())
        except ModelRequestError as error:
            messages.pop()
            print(f"请求失败：{error}", file=sys.stderr)
            continue

        messages.append({"role": "assistant", "content": reply})
        print(f"模型：{reply}")


if __name__ == "__main__":
    raise SystemExit(main())
