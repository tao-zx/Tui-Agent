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

        with (
            patch("main.load_config", return_value=config),
            patch("main.get_reply", side_effect=["第一轮回复", "第二轮回复"]) as get_reply,
            patch("builtins.input", side_effect=["你好", "接着刚才的话题", "/exit"]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = main.main()

        self.assertEqual(result, 0)
        self.assertEqual(
            get_reply.call_args_list[0].args[1],
            [{"role": "user", "content": "你好"}],
        )
        self.assertEqual(
            get_reply.call_args_list[1].args[1],
            [
                {"role": "user", "content": "你好"},
                {"role": "assistant", "content": "第一轮回复"},
                {"role": "user", "content": "接着刚才的话题"},
            ],
        )


if __name__ == "__main__":
    unittest.main()
