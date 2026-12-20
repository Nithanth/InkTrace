import argparse
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from inktrace import config as cfg_mod
from inktrace.align import build_actions
from inktrace.annotate import annotate_episode, describe_action
from inktrace.export import export_dataset, resolve_episodes, ExportProblem
from inktrace.review import review_episode
from test_annotate import make_episode, fake_send


class TestConfig(unittest.TestCase):
    def test_defaults_when_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = cfg_mod.load_config(Path(tmp) / "nope.json")
            self.assertEqual(cfg["mode"], "local")
            self.assertEqual(cfg["provider"], "ollama")

    def test_save_and_load_permissions(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "config.json"
            cfg_mod.save_config({
                "mode": "remote", "provider": "openai",
                "endpoint": "https://example.com", "model": "m1", "api_key": "wk-1234567890abcdef",
            }, path=p)
            self.assertEqual(oct(os.stat(p).st_mode & 0o777), "0o600")
            loaded = cfg_mod.load_config(p)
            self.assertEqual(loaded["mode"], "remote")
            self.assertEqual(loaded["model"], "m1")

    def test_mask_secret(self):
        self.assertIsNone(cfg_mod.mask_secret(None))
        self.assertEqual(cfg_mod.mask_secret("short"), "***")
        masked = cfg_mod.mask_secret("wk-1234567890abcdef")
        self.assertTrue(masked.startswith("wk-123"))
        self.assertTrue(masked.endswith("cdef"))
        self.assertNotIn("7890", masked)

    def test_resolve_runtime_saved_remote_and_local_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "config.json"
            cfg_mod.save_config({
                "mode": "remote", "provider": "openai",
                "endpoint": "https://inference.us-west.modal.direct",
                "model": "ep-inkling", "api_key": "wk-test-key",
            }, path=p)
            args = argparse.Namespace(provider=None, endpoint=None, model=None, allow_remote=False, local=False)
            rt = cfg_mod.resolve_runtime(args, config_path=p)
            self.assertEqual(rt["mode"], "remote")
            self.assertTrue(rt["allow_remote"])
            self.assertEqual(rt["model"], "ep-inkling")

            # --local forces loopback even when remote is saved
            args_local = argparse.Namespace(provider=None, endpoint=None, model=None, allow_remote=False, local=True)
            rt2 = cfg_mod.resolve_runtime(args_local, config_path=p)
            self.assertEqual(rt2["mode"], "local")
            self.assertFalse(rt2["allow_remote"])

            # one-off different remote --endpoint still requires --allow-remote and doesn't leak saved key
            args_other = argparse.Namespace(
                provider="openai", endpoint="https://other.example.com",
                model="x", allow_remote=False, local=False)
            rt3 = cfg_mod.resolve_runtime(args_other, config_path=p)
            self.assertFalse(rt3["allow_remote"])
            self.assertIsNone(rt3["api_key"])

            # trailing slash on matching saved remote endpoint still matches
            args_same = argparse.Namespace(
                provider=None, endpoint="https://inference.us-west.modal.direct/",
                model=None, allow_remote=False, local=False)
            rt4 = cfg_mod.resolve_runtime(args_same, config_path=p)
            self.assertTrue(rt4["allow_remote"])

    def test_config_local_loopback_custom_endpoint(self):
        from inktrace import capture as cap, cli
        with tempfile.TemporaryDirectory() as tmp:
            old_path = cfg_mod.CONFIG_PATH
            cfg_mod.CONFIG_PATH = Path(tmp) / "config.json"
            try:
                # Non-loopback rejected by `config local`
                args_bad = argparse.Namespace(
                    config_action="local", endpoint="https://api.example.com",
                    model="m1", provider=None)
                with self.assertRaises(cap.Problem):
                    cli.cmd_config(args_bad)
                # Loopback MLX / LM Studio / local vLLM accepted and auto-detects chat protocol
                args_mlx = argparse.Namespace(
                    config_action="local", endpoint="http://127.0.0.1:8080/",
                    model="mlx-community/Qwen2.5-VL-7B-Instruct-4bit", provider=None)
                cli.cmd_config(args_mlx)
                saved = cfg_mod.load_config(cfg_mod.CONFIG_PATH)
                self.assertEqual(saved["mode"], "local")
                self.assertEqual(saved["provider"], "openai")
                self.assertEqual(saved["endpoint"], "http://127.0.0.1:8080")
                self.assertEqual(saved["model"], "mlx-community/Qwen2.5-VL-7B-Instruct-4bit")
                self.assertIsNone(saved["api_key"])

                # Switching remote -> local clears saved remote api_key
                args_rem = argparse.Namespace(
                    config_action="remote", endpoint="https://example.com",
                    model="m1", provider="openai", api_key="secret-key-123456")
                cli.cmd_config(args_rem)
                self.assertEqual(cfg_mod.load_config(cfg_mod.CONFIG_PATH)["api_key"], "secret-key-123456")
                cli.cmd_config(args_mlx)
                self.assertIsNone(cfg_mod.load_config(cfg_mod.CONFIG_PATH)["api_key"])
            finally:
                cfg_mod.CONFIG_PATH = old_path


class TestCrossAppAndParallel(unittest.TestCase):
    def test_app_attribution_flows_through_align_and_describe(self):
        rows = [
            {"type": "frame", "seq": 1, "t": 0.5, "file": "frames/000001.jpg"},
            {"type": "frame", "seq": 2, "t": 2.0, "file": "frames/000002.jpg"},
            {"type": "event", "seq": 1, "t": 1.0, "kind": "mouse_down",
             "x": 500, "y": 400, "button": "left", "app": "Notes"},
            {"type": "event", "seq": 2, "t": 1.1, "kind": "mouse_up",
             "x": 500, "y": 400, "button": "left", "app": "Notes"},
        ]
        acts = build_actions(rows, {"x": 0, "y": 0, "w": 1000, "h": 800})
        self.assertEqual(acts[0]["input"]["app"], "Notes")
        desc = describe_action(acts[0], {"frames/000001.jpg": 1, "frames/000002.jpg": 2})
        self.assertIn("[Notes]", desc)

    def test_parallel_batch_annotation_matches_sequential(self):
        with tempfile.TemporaryDirectory() as tmp:
            ep = make_episode(tmp)
            trace_path, info = annotate_episode(ep, send=fake_send, check_model=False, quiet=True, workers=3)
            self.assertEqual(info["labeled"], 6)
            rows = [json.loads(l) for l in trace_path.read_text().splitlines()]
            self.assertEqual([r["step"] for r in rows], [1, 2, 3, 4, 5, 6])


class TestReview(unittest.TestCase):
    def test_review_accept_edit_reject_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ep = make_episode(root / "episodes")
            annotate_episode(ep, send=fake_send, check_model=False, quiet=True)
            # accept step 1, edit step 2, reject step 3, quit on step 4
            answers = iter(["", "e", "review code box", "entered A7", "x", "q"])
            out, counts = review_episode(ep, all_steps=True, prompt_fn=lambda _: next(answers))
            self.assertTrue(out.exists())
            self.assertEqual(oct(os.stat(out).st_mode & 0o777), "0o600")
            self.assertEqual(counts, {"accepted": 1, "edited": 1, "rejected": 1, "total": 6})

            rows = [json.loads(l) for l in out.read_text().splitlines()]
            self.assertEqual(rows[0]["review_state"], "accepted")
            self.assertEqual(rows[0]["label_source"], "hybrid")
            self.assertEqual(rows[1]["review_state"], "edited")
            self.assertEqual(rows[1]["label_source"], "human")
            self.assertEqual(rows[1]["target"], "review code box")
            self.assertEqual(rows[2]["review_state"], "rejected")

            # export prefers trace.reviewed.jsonl and skips rejected step 3
            _, manifest = export_dataset([ep], "reviewed-ds", out_root=root / "datasets")
            self.assertEqual(manifest["stats"]["skipped_rows"], 1)
            self.assertEqual(manifest["stats"]["sft"], 5)
            self.assertEqual(manifest["stats"]["human_rows"], 2)  # hybrid + human

    def test_resolve_episodes_all_and_tag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "episodes"
            ep1 = make_episode(root)
            ep2 = make_episode(root)
            # Tag ep1 as eval, ep2 as form; only annotate ep1 & ep2, leave ep3 unannotated
            for ep, tag in ((ep1, "eval"), (ep2, "form")):
                m = json.loads((ep / "meta.json").read_text())
                m["tag"] = tag
                (ep / "meta.json").write_text(json.dumps(m))
                annotate_episode(ep, send=fake_send, check_model=False, quiet=True)
            ep3 = make_episode(root)  # unannotated
            self.assertEqual(len(resolve_episodes([], root=root, all_episodes=True)), 2)
            tagged = resolve_episodes([], root=root, tag="eval")
            self.assertEqual(tagged, [ep1])
            with self.assertRaises(ExportProblem):
                resolve_episodes([], root=root, tag="nonexistent")

    def test_multi_tag_and_filtering_and_run_check(self):
        from inktrace.capture import run_check
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "episodes"
            ep1 = make_episode(root)
            ep2 = make_episode(root)
            for ep, tags in ((ep1, ["form", "eval"]), (ep2, ["form", "peft"])):
                m = json.loads((ep / "meta.json").read_text())
                m["tags"] = tags
                (ep / "meta.json").write_text(json.dumps(m))
                annotate_episode(ep, send=fake_send, check_model=False, quiet=True)
            self.assertEqual(len(resolve_episodes([], root=root, tag=["form"])), 2)
            self.assertEqual(resolve_episodes([], root=root, tag=["form", "eval"]), [ep1])
            with self.assertRaises(ExportProblem):
                resolve_episodes([], root=root, tag=["eval", "peft"])

        ok = run_check("echo hi")
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["exit_code"], 0)
        self.assertEqual(ok["output"], "hi")
        bad = run_check("exit 7")
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["exit_code"], 7)

    def test_review_skips_when_nothing_flagged_and_export_quality_gates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "episodes"
            ep1 = make_episode(root)
            ep2 = make_episode(root)
            annotate_episode(ep1, send=fake_send, check_model=False, quiet=True)
            annotate_episode(ep2, send=fake_send, check_model=False, quiet=True)
            # All 6 steps are high confidence & windowed -> review without --all exits cleanly
            out, counts = review_episode(ep1, all_steps=False, prompt_fn=lambda _: "q")
            self.assertIsNone(out)
            self.assertEqual(counts["total"], 6)
            # Mark ep1 as reviewed + check passed; ep2 unreviewed + check failed
            answers = iter(["", "q"])
            review_episode(ep1, all_steps=True, prompt_fn=lambda _: next(answers))
            for ep, passed in ((ep1, True), (ep2, False)):
                m = json.loads((ep / "meta.json").read_text())
                m["check"] = {"cmd": "test", "exit_code": 0 if passed else 1, "passed": passed}
                (ep / "meta.json").write_text(json.dumps(m))
            self.assertEqual(resolve_episodes([], root=root, only_reviewed=True), [ep1])
            self.assertEqual(resolve_episodes([], root=root, only_passed=True), [ep1])
            self.assertEqual(resolve_episodes([], root=root, only_reviewed=True, only_passed=True), [ep1])


if __name__ == "__main__":
    unittest.main()
