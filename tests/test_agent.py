import contextlib
import io
import locale
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent import (
    ToolExecutionError,
    read_file,
    replace_in_file,
    run_agent,
    run_command,
    write_file,
    _command_output,
)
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


class RunCommandTests(unittest.TestCase):
    def test_rejection_does_not_execute_and_returns_result(self):
        with (
            patch("builtins.input", return_value="n"),
            patch("agent.subprocess.run") as subprocess_run,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = run_command(Path.cwd(), "echo hello")

        self.assertIn("用户拒绝", result)
        subprocess_run.assert_not_called()

    def test_approval_runs_in_workspace_with_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            completed = subprocess.CompletedProcess(
                args="echo hello", returncode=0, stdout="hello\n", stderr=""
            )
            with (
                patch("builtins.input", return_value="y"),
                patch("agent.subprocess.run", return_value=completed) as subprocess_run,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                result = run_command(workspace, "echo hello")

        self.assertIn("退出码：0", result)
        self.assertIn("hello", result)
        self.assertEqual(subprocess_run.call_args.kwargs["cwd"], workspace)
        self.assertEqual(subprocess_run.call_args.kwargs["timeout"], 30)
        self.assertFalse(subprocess_run.call_args.kwargs["text"])

    def test_timeout_returns_timeout_status(self):
        timeout = subprocess.TimeoutExpired("long command", 30, output=b"started")
        with (
            patch("builtins.input", return_value="y"),
            patch("agent.subprocess.run", side_effect=timeout),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = run_command(Path.cwd(), "long command")

        self.assertIn("超过 30 秒", result)
        self.assertIn("started", result)

    def test_command_output_decodes_utf8_and_system_encoded_bytes(self):
        utf8_text = "具身 AGDR".encode("utf-8")
        self.assertEqual(_command_output(utf8_text, None), "具身 AGDR")

        system_encoded_text = "中文路径".encode("cp936")
        with patch("agent.locale.getpreferredencoding", return_value="cp936"):
            self.assertEqual(_command_output(system_encoded_text, None), "中文路径")

    def test_long_output_is_truncated(self):
        completed = subprocess.CompletedProcess(
            args="large output", returncode=0, stdout="x" * 3500, stderr=""
        )
        with (
            patch("builtins.input", return_value="y"),
            patch("agent.subprocess.run", return_value=completed),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = run_command(Path.cwd(), "large output")

        self.assertLess(len(result), 3300)
        self.assertIn("已截断", result)

    def test_dangerous_commands_show_warnings_before_confirmation(self):
        dangerous_commands = [
            ("rm -rf build", "rm -rf"),
            ("rm -fr build", "rm -rf"),
            ("sudo apt install package", "sudo"),
            ("git push origin main", "git push"),
            ("cat .env", ".env 配置"),
            ("type C:\\Users\\me\\.ssh\\id_rsa", ".ssh 路径"),
            ("Remove-Item build -Recurse -Force", "Remove-Item"),
        ]

        for command, expected_warning in dangerous_commands:
            with self.subTest(command=command):
                output = io.StringIO()
                with (
                    patch("builtins.input", return_value="n"),
                    patch("agent.subprocess.run") as subprocess_run,
                    contextlib.redirect_stdout(output),
                ):
                    result = run_command(Path.cwd(), command)

                self.assertIn("危险操作警告", output.getvalue())
                self.assertIn(expected_warning, output.getvalue())
                self.assertIn("用户拒绝", result)
                subprocess_run.assert_not_called()

    def test_tool_call_rejection_is_returned_to_model(self):
        config = AgentConfig(
            base_url="https://api.deepseek.com",
            api_key="test-key",
            model="deepseek-chat",
        )
        tool_request = ChatCompletion(
            message={
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "command-call",
                        "type": "function",
                        "function": {
                            "name": "run_command",
                            "arguments": '{"command":"echo hello"}',
                        },
                    }
                ],
            },
            finish_reason="tool_calls",
        )
        final_reply = ChatCompletion(
            message={"role": "assistant", "content": "我会按你的选择继续。"},
            finish_reason="stop",
        )

        with tempfile.TemporaryDirectory() as directory:
            messages = [{"role": "user", "content": "运行 echo hello"}]
            with (
                patch("builtins.input", return_value="n"),
                patch("agent.get_completion", side_effect=[tool_request, final_reply]) as get_completion,
                patch("agent.subprocess.run") as subprocess_run,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                reply = run_agent(config, messages, Path(directory))

        self.assertEqual(reply, "我会按你的选择继续。")
        self.assertEqual(messages[2]["role"], "tool")
        self.assertIn("用户拒绝", messages[2]["content"])
        self.assertEqual(get_completion.call_count, 2)
        subprocess_run.assert_not_called()


class FileChangeTests(unittest.TestCase):
    def test_write_file_shows_diff_and_writes_after_approval(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            target = workspace / "notes.txt"
            target.write_text("before\n", encoding="utf-8")
            output = io.StringIO()
            with (
                patch("builtins.input", return_value="y"),
                contextlib.redirect_stdout(output),
            ):
                result = write_file(workspace, "notes.txt", "after\n")

            self.assertEqual(target.read_text(encoding="utf-8"), "after\n")
            self.assertIn("-before", output.getvalue())
            self.assertIn("+after", output.getvalue())
            self.assertIn("文件已更新", result)

    def test_write_file_does_not_change_file_after_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            target = workspace / "notes.txt"
            target.write_text("before\n", encoding="utf-8")
            with (
                patch("builtins.input", return_value="n"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                result = write_file(workspace, "notes.txt", "after\n")

            self.assertEqual(target.read_text(encoding="utf-8"), "before\n")
            self.assertIn("用户拒绝", result)

    def test_replace_in_file_requires_unique_match_and_applies_change(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            target = workspace / "notes.txt"
            target.write_text("status: old\n", encoding="utf-8")
            with (
                patch("builtins.input", return_value="y"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                result = replace_in_file(workspace, "notes.txt", "old", "new")

            self.assertEqual(target.read_text(encoding="utf-8"), "status: new\n")
            self.assertIn("文件已更新", result)

            target.write_text("old and old\n", encoding="utf-8")
            with self.assertRaisesRegex(ToolExecutionError, "恰好出现一次"):
                replace_in_file(workspace, "notes.txt", "old", "new")

    def test_file_change_rejects_path_outside_workspace_before_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory) / "workspace"
            workspace.mkdir()
            with (
                patch("builtins.input") as user_input,
                self.assertRaisesRegex(ToolExecutionError, "工作目录之外"),
            ):
                write_file(workspace, "../outside.txt", "content")

            user_input.assert_not_called()


if __name__ == "__main__":
    unittest.main()
