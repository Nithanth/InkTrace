import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from inktrace.ollama import chat_path, parse_endpoint, require_allowed, OllamaProblem


class TestEndpoints(unittest.TestCase):
    def test_default_when_none(self):
        host, port, tls = parse_endpoint(None)
        self.assertEqual((host, port, tls), ("127.0.0.1", 11434, False))

    def test_full_url(self):
        self.assertEqual(parse_endpoint("http://10.0.0.5:11434"), ("10.0.0.5", 11434, False))

    def test_https_default_port(self):
        self.assertEqual(parse_endpoint("https://api.openai.com"), ("api.openai.com", 443, True))

    def test_bare_host(self):
        self.assertEqual(parse_endpoint("vm-host.local"), ("vm-host.local", 11434, False))

    def test_trailing_slash_ok(self):
        self.assertEqual(parse_endpoint("http://10.0.0.5:11434/")[0], "10.0.0.5")

    def test_junk_rejected(self):
        with self.assertRaises(OllamaProblem):
            parse_endpoint("ftp://weird")

    def test_chat_path_preserves_base_paths(self):
        self.assertEqual(chat_path("https://inference.us-west.modal.direct"), "/v1/chat/completions")
        self.assertEqual(chat_path("https://openrouter.ai/api/v1"), "/api/v1/chat/completions")
        self.assertEqual(chat_path("http://127.0.0.1:1234/v1/"), "/v1/chat/completions")
        self.assertEqual(chat_path("https://generativelanguage.googleapis.com/v1beta/openai"),
                         "/v1beta/openai/chat/completions")
        self.assertEqual(chat_path("https://proxy.local/llm"), "/llm/v1/chat/completions")


class TestRemoteGuardrail(unittest.TestCase):
    def test_loopback_always_allowed(self):
        for host in ("http://127.0.0.1:11434", "http://localhost:11434", None):
            require_allowed(host, allow_remote=False)  # must not raise

    def test_remote_blocked_by_default(self):
        with self.assertRaises(OllamaProblem) as ctx:
            require_allowed("http://10.0.0.5:11434", allow_remote=False)
        self.assertIn("--allow-remote", str(ctx.exception))

    def test_remote_allowed_with_flag(self):
        require_allowed("http://10.0.0.5:11434", allow_remote=True)  # must not raise

    def test_public_api_blocked_by_default(self):
        with self.assertRaises(OllamaProblem):
            require_allowed("https://api.openai.com", allow_remote=False)


if __name__ == "__main__":
    unittest.main()
