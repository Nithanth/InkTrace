import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from inktrace.cli import main
from inktrace.episode import EpisodeWriter


def make_episode(root):
    writer = EpisodeWriter(root=root, title="demo")
    writer.handle({"type": "start", "t": 0.0, "fps": 2.0,
                   "window": {"i": 0, "app": "Safari", "title": "T", "x": 0, "y": 0, "w": 1, "h": 1}})
    writer.handle({"type": "event", "seq": 1, "t": 1.0, "kind": "mouse_down", "x": 1, "y": 2, "button": "left"})
    writer.handle({"type": "event", "seq": 2, "t": 2.0, "kind": "key_down", "keycode": 0, "chars": "a", "flags": []})
    writer.handle({"type": "end", "t": 3.0})
    return writer.finalize(duration_s=3.0, stopped_by="user")


class TestCli(unittest.TestCase):
    def test_help_no_args(self):
        out = io.StringIO()
        with redirect_stdout(out):
            rc = main([])
        self.assertEqual(rc, 0)
        self.assertIn("record", out.getvalue())

    def test_episodes_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            with redirect_stdout(out):
                rc = main(["episodes", "--root", tmp])
            self.assertEqual(rc, 0)
            self.assertIn("No episodes", out.getvalue())

    def test_episodes_listed(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_episode(tmp)
            out = io.StringIO()
            with redirect_stdout(out):
                rc = main(["episodes", "--root", tmp])
            self.assertEqual(rc, 0)
            self.assertIn("demo", out.getvalue())
            self.assertIn("2 events", out.getvalue())

    def test_show_latest(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_episode(tmp)
            out = io.StringIO()
            with redirect_stdout(out):
                rc = main(["show", "--root", tmp])
            self.assertEqual(rc, 0)
            self.assertIn("mouse_down", out.getvalue())
            self.assertIn("key_down", out.getvalue())

    def test_show_jsonl_is_machine_clean(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = make_episode(tmp)
            out = io.StringIO()
            with redirect_stdout(out):
                rc = main(["show", str(path), "--jsonl"])
            self.assertEqual(rc, 0)
            lines = [l for l in out.getvalue().splitlines() if l.startswith("{")]
            self.assertTrue(lines)
            import json
            for line in lines:
                json.loads(line)

    def test_record_requires_tty(self):
        out = io.StringIO()
        sys.stdin = io.StringIO("")  # not a tty
        try:
            rc = main(["record", "x"])
        finally:
            sys.stdin = sys.__stdin__
        self.assertEqual(rc, 1)

    def test_show_missing_episode_returns_clean_error(self):
        rc = main(["show", "/nonexistent/inktrace/episode"])
        self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
