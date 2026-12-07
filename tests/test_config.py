import unittest

from config import AgentConfig, ConfigurationError, load_config


class LoadConfigTests(unittest.TestCase):
    def test_loads_values_and_removes_trailing_slash(self):
        config = load_config(
            {
                "OPENAI_BASE_URL": "https://api.deepseek.com/",
                "OPENAI_API_KEY": "local-test-key",
                "OPENAI_MODEL": "deepseek-chat",
            }
        )

        self.assertEqual(
            config,
            AgentConfig(
                base_url="https://api.deepseek.com",
                api_key="local-test-key",
                model="deepseek-chat",
            ),
        )

    def test_missing_values_are_reported_without_exposing_key(self):
        with self.assertRaises(ConfigurationError) as error:
            load_config({"OPENAI_API_KEY": "secret-test-value"})

        self.assertIn("API 地址", str(error.exception))
        self.assertIn("模型名", str(error.exception))
        self.assertNotIn("secret-test-value", str(error.exception))


if __name__ == "__main__":
    unittest.main()
