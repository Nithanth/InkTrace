import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from inktrace import ollama as ol
from inktrace.ollama import chat_path, parse_endpoint, require_allowed, resolve_model, OllamaProblem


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


class TestModelResolutionAndErrors(unittest.TestCase):
    def test_resolve_model_prefers_exact_over_family_prefix(self):
        installed = ["qwen2.5vl:3b", "qwen2.5vl:7b"]
        with mock.patch.object(ol, "installed_models", return_value=installed):
            self.assertEqual(resolve_model("qwen2.5vl:7b"), "qwen2.5vl:7b")
            self.assertEqual(resolve_model("qwen2.5vl"), "qwen2.5vl:3b")
            self.assertEqual(resolve_model("missing:7b"), "missing:7b")

    def test_post_handles_dict_error_body(self):
        class FakeReply:
            status = 400
            def read(self, n=-1):
                return b'{"error": {"message": "bad request"}}'

        class FakeConn:
            def request(self, *a, **kw): pass
            def getresponse(self): return FakeReply()
            def close(self): pass

        with mock.patch.object(ol, "_connect", return_value=FakeConn()):
            with self.assertRaises(OllamaProblem) as ctx:
                ol._post("/api/chat", {}, 10)
            self.assertIn("bad request", str(ctx.exception))

    def test_openai_api_key_not_used_for_third_party_host(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-secret"}, clear=False):
            os.environ.pop("INKTRACE_API_KEY", None)
            with self.assertRaises(OllamaProblem):
                ol.openai_chat("m1", [{"role": "user", "content": "hi"}],
                               endpoint="https://inference.us-west.modal.direct")


if __name__ == "__main__":
    unittest.main()
