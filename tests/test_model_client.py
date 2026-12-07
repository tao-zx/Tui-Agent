import io
import json
import unittest
import urllib.error
from unittest.mock import patch

from config import AgentConfig
from model_client import ModelRequestError, get_reply


class GetReplyTests(unittest.TestCase):
    def setUp(self):
        self.config = AgentConfig(
            base_url="https://api.deepseek.com",
            api_key="test-key",
            model="deepseek-chat",
        )

    @patch("model_client.urllib.request.urlopen")
    def test_sends_chat_request_and_returns_text(self, mock_urlopen):
        response_body = json.dumps(
            {"choices": [{"message": {"content": "你好！"}}]}
        ).encode("utf-8")
        mock_urlopen.return_value = io.BytesIO(response_body)

        reply = get_reply(self.config, [{"role": "user", "content": "你好"}])

        self.assertEqual(reply, "你好！")
        request = mock_urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.deepseek.com/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        sent_body = json.loads(request.data.decode("utf-8"))
        self.assertEqual(sent_body["model"], "deepseek-chat")
        self.assertEqual(sent_body["messages"], [{"role": "user", "content": "你好"}])

    @patch("model_client.urllib.request.urlopen")
    def test_http_error_does_not_expose_api_key(self, mock_urlopen):
        mock_urlopen.side_effect = urllib.error.HTTPError(
            url="https://api.deepseek.com/chat/completions",
            code=401,
            msg="Unauthorized",
            hdrs=None,
            fp=io.BytesIO(b"error"),
        )

        with self.assertRaises(ModelRequestError) as error:
            get_reply(self.config, [{"role": "user", "content": "hello"}])

        self.assertIn("HTTP 401", str(error.exception))
        self.assertNotIn(self.config.api_key, str(error.exception))

    @patch("model_client.urllib.request.urlopen")
    def test_invalid_response_is_reported(self, mock_urlopen):
        mock_urlopen.return_value = io.BytesIO(b'{"choices": []}')

        with self.assertRaisesRegex(ModelRequestError, "缺少 assistant 消息"):
            get_reply(self.config, [{"role": "user", "content": "hello"}])


if __name__ == "__main__":
    unittest.main()
