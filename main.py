"""Run a multi-turn terminal agent in the selected workspace."""

import argparse
import sys
from pathlib import Path
from typing import Any

from agent import run_agent
from config import ConfigurationError, load_config
from context_manager import compact_messages
from model_client import ModelRequestError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="运行终端 TUI Agent")
    parser.add_argument(
        "--workspace",
        default=".",
        help="Agent 文件工具可访问的目录，默认为当前目录",
    )
    args = parser.parse_args(argv)

    try:
        config = load_config()
    except ConfigurationError as error:
        print(f"配置错误：{error}", file=sys.stderr)
        return 1

    try:
        workspace = Path(args.workspace).expanduser().resolve(strict=True)
    except OSError:
        print(f"工作目录不存在：{args.workspace}", file=sys.stderr)
        return 1
    if not workspace.is_dir():
        print(f"工作目录不是文件夹：{workspace}", file=sys.stderr)
        return 1

    print(f"工作目录：{workspace}")
    print("输入 /compact 压缩对话，输入 /exit 退出。")
    messages: list[dict[str, Any]] = []
    while True:
        try:
            user_text = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            return 0

        if user_text == "/exit":
            print("已退出。")
            return 0
        if user_text == "/compact":
            try:
                if compact_messages(config, messages):
                    print("对话历史已压缩，最初的任务说明已保留。")
                else:
                    print("目前没有可压缩的对话历史。")
            except ModelRequestError as error:
                print(f"压缩失败：{error}", file=sys.stderr)
            continue
        if not user_text:
            print("请输入一条消息。", file=sys.stderr)
            continue

        turn_start = len(messages)
        messages.append({"role": "user", "content": user_text})
        try:
            run_agent(config, messages, workspace)
        except ModelRequestError as error:
            del messages[turn_start:]
            print(f"请求失败：{error}", file=sys.stderr)
            continue


if __name__ == "__main__":
    raise SystemExit(main())
