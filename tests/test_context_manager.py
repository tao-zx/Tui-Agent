import unittest
from unittest.mock import patch

from config import AgentConfig
from context_manager import (
    MAX_CONTEXT_TOKENS,
    compact_if_needed,
    compact_messages,
    estimate_tokens,
)
from model_client import ChatCompletion


class ContextManagerTests(unittest.TestCase):
    def setUp(self):
        self.config = AgentConfig(
            base_url="https://api.deepseek.com",
            api_key="test-key",
            model="deepseek-chat",
        )

    def test_estimate_tokens_grows_with_conversation(self):
        short_history = [{"role": "user", "content": "hi"}]
        long_history = short_history + [
            {"role": "assistant", "content": "long " * 1000}
        ]

        self.assertGreater(estimate_tokens(long_history), estimate_tokens(short_history))

    @patch("context_manager.get_completion")
    def test_compaction_preserves_original_task_and_uses_no_tools(self, get_completion):
        get_completion.return_value = ChatCompletion(
            message={"role": "assistant", "content": "已读取文件，用户要求保留原格式。"},
            finish_reason="stop",
        )
        messages = [
            {"role": "user", "content": "请分析项目并保留原格式"},
            {"role": "assistant", "content": "我先读取文件。"},
            {"role": "tool", "tool_call_id": "read-1", "content": "源文件内容"},
            {"role": "assistant", "content": "文件已经分析。"},
        ]

        compacted = compact_messages(self.config, messages)

        self.assertTrue(compacted)
        self.assertEqual(messages[0], {"role": "user", "content": "请分析项目并保留原格式"})
        self.assertEqual(messages[1]["role"], "assistant")
        self.assertIn("已读取文件", messages[1]["content"])
        self.assertEqual(len(messages), 2)
        self.assertEqual(get_completion.call_args.kwargs, {})
        self.assertEqual(len(get_completion.call_args.args), 2)

    @patch("context_manager.get_completion")
    def test_automatic_compaction_runs_only_above_threshold(self, get_completion):
        get_completion.return_value = ChatCompletion(
            message={"role": "assistant", "content": "摘要"},
            finish_reason="stop",
        )
        messages = [
            {"role": "user", "content": "原始任务"},
            {"role": "assistant", "content": "上下文 " * (MAX_CONTEXT_TOKENS + 1)},
        ]

        compacted = compact_if_needed(self.config, messages)

        self.assertTrue(compacted)
        self.assertEqual(messages[0]["content"], "原始任务")
        get_completion.assert_called_once()

    @patch("context_manager.get_completion")
    def test_small_history_is_not_compacted(self, get_completion):
        messages = [{"role": "user", "content": "简单问题"}]

        compacted = compact_if_needed(self.config, messages)

        self.assertFalse(compacted)
        get_completion.assert_not_called()


if __name__ == "__main__":
    unittest.main()
