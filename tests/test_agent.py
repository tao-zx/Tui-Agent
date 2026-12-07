import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent import ToolExecutionError, read_file, run_agent
from config import AgentConfig
from model_client import ChatCompletion


class ReadFileTests(unittest.TestCase):
    def test_reads_file_inside_workspace(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            (workspace / "notes.txt").write_text("robot notes", encoding="utf-8")

            self.assertEqual(read_file(workspace, "notes.txt"), "robot notes")

    def test_rejects_path_outside_workspace(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory) / "workspace"
            workspace.mkdir()

            with self.assertRaisesRegex(ToolExecutionError, "工作目录之外"):
                read_file(workspace, "../private.txt")

    def test_rejects_environment_secret_file(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            (workspace / ".env").write_text("SECRET=value", encoding="utf-8")

            with self.assertRaisesRegex(ToolExecutionError, "可能包含密钥"):
                read_file(workspace, ".env")

    def test_rejects_symlink_that_points_outside_workspace(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "workspace"
            workspace.mkdir()
            secret_file = root / "private.txt"
            secret_file.write_text("private", encoding="utf-8")
            link = workspace / "linked.txt"
            try:
                link.symlink_to(secret_file)
            except (NotImplementedError, OSError) as error:
                self.skipTest(f"当前系统不允许创建符号链接：{error}")

            with self.assertRaisesRegex(ToolExecutionError, "工作目录之外"):
                read_file(workspace, "linked.txt")


class AgentLoopTests(unittest.TestCase):
    def test_executes_read_tool_and_returns_result_to_model(self):
        config = AgentConfig(
            base_url="https://api.deepseek.com",
            api_key="test-key",
            model="deepseek-chat",
        )
        first_reply = ChatCompletion(
            message={
                "role": "assistant",
                "content": "我先读取文件。",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"path":"notes.txt"}',
                        },
                    }
                ],
            },
            finish_reason="tool_calls",
        )
        final_reply = ChatCompletion(
            message={"role": "assistant", "content": "文件写着 robot notes。"},
            finish_reason="stop",
        )

        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            (workspace / "notes.txt").write_text("robot notes", encoding="utf-8")
            messages = [{"role": "user", "content": "读 notes.txt"}]
            completions = iter([first_reply, final_reply])
            captured_requests = []

            def fake_get_completion(_config, received_messages, _tools):
                captured_requests.append(
                    [message.copy() for message in received_messages]
                )
                return next(completions)

            with (
                patch("agent.get_completion", side_effect=fake_get_completion),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                result = run_agent(config, messages, workspace)

        self.assertEqual(result, "文件写着 robot notes。")
        self.assertEqual(messages[-2]["role"], "tool")
        self.assertEqual(messages[-2]["tool_call_id"], "call-1")
        self.assertEqual(messages[-2]["content"], "robot notes")
        self.assertEqual(len(captured_requests), 2)
        second_request = captured_requests[1]
        self.assertEqual(second_request[-1]["role"], "tool")
        self.assertEqual(second_request[-1]["content"], "robot notes")


if __name__ == "__main__":
    unittest.main()
