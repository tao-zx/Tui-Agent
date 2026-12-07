"""Tool execution and the model-tool loop for the terminal agent."""

import json
import subprocess
from pathlib import Path, PureWindowsPath
from typing import Any

from config import AgentConfig
from model_client import ChatCompletion, ModelRequestError, get_completion


MAX_AGENT_STEPS = 10
MAX_TOOL_RESULT = 4000
MAX_DISPLAY_RESULT = 500
COMMAND_TIMEOUT_SECONDS = 30
MAX_COMMAND_OUTPUT = 3000

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "在工作目录中运行一条命令。程序会在执行前向用户确认",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "要在工作目录运行的命令",
                    }
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取工作目录内的 UTF-8 文本文件",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "相对于工作目录的文件路径",
                    }
                },
                "required": ["path"],
            },
        },
    }
]


class ToolExecutionError(ValueError):
    """Raised when a requested tool cannot safely complete its operation."""


def read_file(workspace: Path, path: str) -> str:
    """Read a UTF-8 file after verifying it stays within the workspace."""
    requested_path = Path(path)
    windows_path = PureWindowsPath(path)
    if requested_path.is_absolute() or windows_path.is_absolute() or windows_path.drive:
        raise ToolExecutionError("只允许使用相对于工作目录的路径")

    root = workspace.resolve(strict=True)
    target = (root / requested_path).resolve(strict=False)
    if target == root or root not in target.parents:
        raise ToolExecutionError("拒绝访问工作目录之外的路径")

    relative_parts = [part.lower() for part in target.relative_to(root).parts]
    for part in relative_parts:
        if part == ".ssh":
            raise ToolExecutionError("拒绝读取 SSH 密钥目录")
        if part == ".env" or (part.startswith(".env.") and part != ".env.example"):
            raise ToolExecutionError("拒绝读取可能包含密钥的环境配置文件")

    if not target.exists():
        raise FileNotFoundError(f"文件不存在：{path}")
    if not target.is_file():
        raise ToolExecutionError("目标不是文件")
    return target.read_text(encoding="utf-8")


def _tool_result(name: str, arguments: Any, workspace: Path) -> str:
    try:
        if not isinstance(arguments, dict):
            raise ToolExecutionError("工具参数必须是对象")
        if name == "read_file":
            if not isinstance(arguments.get("path"), str):
                raise ToolExecutionError("read_file 需要字符串参数 path")
            result = read_file(workspace, arguments["path"])
        elif name == "run_command":
            if not isinstance(arguments.get("command"), str):
                raise ToolExecutionError("run_command 需要字符串参数 command")
            result = run_command(workspace, arguments["command"])
        else:
            raise ToolExecutionError(f"未知工具：{name}")
    except (OSError, RuntimeError, UnicodeError, ToolExecutionError) as error:
        result = f"工具错误：{error}"

    if len(result) > MAX_TOOL_RESULT:
        return result[:MAX_TOOL_RESULT] + f"\n……（结果过长，已截断，原长 {len(result)} 字符）"
    return result


def run_command(workspace: Path, command: str) -> str:
    """Ask the user before running a command in the workspace."""
    if not command.strip():
        raise ToolExecutionError("命令不能为空")

    print(f"\n即将运行命令：\n  {command}\n工作目录：{workspace}")
    try:
        approval = input("允许执行吗？输入 y 执行，其他任意键拒绝：").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return "用户拒绝执行这条命令。"

    if approval != "y":
        return "用户拒绝执行这条命令。"

    try:
        completed = subprocess.run(
            command,
            shell=True,
            cwd=workspace,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=COMMAND_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        output = _command_output(error.stdout, error.stderr)
        return _format_command_result(
            f"命令超过 {COMMAND_TIMEOUT_SECONDS} 秒，已终止。", output
        )

    output = _command_output(completed.stdout, completed.stderr)
    return _format_command_result(f"退出码：{completed.returncode}", output)


def _command_output(stdout: str | bytes | None, stderr: str | bytes | None) -> str:
    output_parts = []
    for part in (stdout, stderr):
        if isinstance(part, bytes):
            output_parts.append(part.decode("utf-8", errors="replace"))
        elif part:
            output_parts.append(part)
    return "".join(output_parts)


def _format_command_result(status: str, output: str) -> str:
    if len(output) > MAX_COMMAND_OUTPUT:
        output = output[:MAX_COMMAND_OUTPUT] + (
            f"\n……（命令输出过长，已截断，原长 {len(output)} 字符）"
        )
    return f"{status}\n{output}" if output else status


def _parse_arguments(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        raise ValueError("工具参数必须是 JSON 字符串")
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError("工具参数必须是 JSON 对象")
    return parsed


def _display_tool_result(result: str) -> str:
    preview = result[:MAX_DISPLAY_RESULT]
    if len(result) > MAX_DISPLAY_RESULT:
        preview += f"\n……（界面仅显示前 {MAX_DISPLAY_RESULT} 字符）"
    return preview


def run_agent(
    config: AgentConfig,
    messages: list[dict[str, Any]],
    workspace: Path,
    max_steps: int = MAX_AGENT_STEPS,
) -> str | None:
    """Run the model-tool loop, appending all exchanges to messages."""
    for step in range(1, max_steps + 1):
        completion: ChatCompletion = get_completion(config, messages, TOOL_SPECS)
        assistant_message = completion.message
        messages.append(assistant_message)

        content = assistant_message.get("content")
        if isinstance(content, str) and content:
            print(f"模型：{content}")

        tool_calls = assistant_message.get("tool_calls") or []
        if not tool_calls:
            if completion.finish_reason == "length":
                print("提示：模型回复达到长度上限。")
            return content if isinstance(content, str) else None

        for call in tool_calls:
            if not isinstance(call, dict):
                raise ModelRequestError("模型服务返回的工具调用格式无效")
            call_id = call.get("id")
            function = call.get("function", {})
            if not isinstance(call_id, str) or not isinstance(function, dict):
                raise ModelRequestError("模型服务返回的工具调用缺少必需字段")
            name = function.get("name", "")
            raw_arguments = function.get("arguments", "")
            try:
                arguments = _parse_arguments(raw_arguments)
            except (TypeError, ValueError) as error:
                arguments = {}
                result = f"工具错误：参数格式无效：{error}"
            else:
                result = _tool_result(name, arguments, workspace)

            print(f"\n工具调用：{name}({json.dumps(arguments, ensure_ascii=False)})")
            print(f"工具结果：{_display_tool_result(result)}")
            messages.append(
                {"role": "tool", "tool_call_id": call_id, "content": result}
            )

        if step == max_steps:
            print(f"提示：已达到最大 Agent 轮数 {max_steps}，停止调用。")

    return None
