import contextlib
import io
import unittest
from unittest.mock import patch

import main
from config import AgentConfig


class MainConversationTests(unittest.TestCase):
    def test_follow_up_request_includes_prior_messages(self):
        config = AgentConfig(
            base_url="https://api.deepseek.com",
            api_key="test-key",
            model="deepseek-chat",
        )

        captured_messages = []
        replies = iter(["第一轮回复", "第二轮回复"])

        def fake_run_agent(_config, messages, _workspace):
            captured_messages.append([message.copy() for message in messages])
            messages.append({"role": "assistant", "content": next(replies)})

        with (
            patch("main.load_config", return_value=config),
            patch("main.run_agent", side_effect=fake_run_agent),
            patch("builtins.input", side_effect=["你好", "接着刚才的话题", "/exit"]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = main.main(argv=[])

        self.assertEqual(result, 0)
        self.assertEqual(
            captured_messages[0],
            [{"role": "user", "content": "你好"}],
        )
        self.assertEqual(
            captured_messages[1],
            [
                {"role": "user", "content": "你好"},
                {"role": "assistant", "content": "第一轮回复"},
                {"role": "user", "content": "接着刚才的话题"},
            ],
        )


if __name__ == "__main__":
    unittest.main()
