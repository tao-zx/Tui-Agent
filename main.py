"""Run a single-turn terminal chat with the configured model."""

import sys

from config import ConfigurationError, load_config
from model_client import ModelRequestError, get_reply


def main() -> int:
    try:
        config = load_config()
    except ConfigurationError as error:
        print(f"配置错误：{error}", file=sys.stderr)
        return 1

    try:
        user_text = input("你：").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n已退出。")
        return 0

    if not user_text:
        print("请输入一条消息。", file=sys.stderr)
        return 1

    try:
        reply = get_reply(config, [{"role": "user", "content": user_text}])
    except ModelRequestError as error:
        print(f"请求失败：{error}", file=sys.stderr)
        return 1

    print(f"模型：{reply}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
