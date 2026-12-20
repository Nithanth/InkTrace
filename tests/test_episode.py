import base64
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from inktrace.episode import EpisodeWriter, list_episodes, load_episode, slug

JPEG = base64.b64encode(b"\xff\xd8\xff\xe0fakejpegbytes").decode()


def fake_session():
    """A scripted helper stream: start, frames, mixed input events, end."""
    yield {"type": "start", "t": 0.0, "fps": 2.0,
           "window": {"i": 0, "app": "Safari", "title": "Test", "x": 10, "y": 20, "w": 800, "h": 600}}
    yield {"type": "frame", "seq": 1, "t": 0.02, "w": 800, "h": 600, "jpeg": JPEG}
    yield {"type": "event", "seq": 1, "t": 1.0, "kind": "mouse_down", "x": 100, "y": 200, "button": "left"}
    yield {"type": "event", "seq": 2, "t": 1.1, "kind": "mouse_up", "x": 100, "y": 200, "button": "left"}
    yield {"type": "frame", "seq": 2, "t": 1.52, "w": 800, "h": 600, "jpeg": JPEG}
    yield {"type": "event", "seq": 3, "t": 2.0, "kind": "key_down", "keycode": 0, "chars": "a", "flags": []}
    yield {"type": "event", "seq": 4, "t": 2.4, "kind": "key_down", "keycode": 36, "chars": "\r", "flags": []}
    yield {"type": "event", "seq": 5, "t": 3.0, "kind": "scroll", "x": 300, "y": 300, "dx": 0, "dy": -4}
    yield {"type": "frame", "seq": 3, "t": 3.51, "w": 800, "h": 600, "jpeg": JPEG}
    yield {"type": "end", "t": 4.0}


class TestEpisodeWriter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write_fake(self, title="test session"):
        writer = EpisodeWriter(root=self.root, title=title)
        for msg in fake_session():
            writer.handle(msg)
        return writer.finalize(duration_s=4.0, stopped_by="user")

    def test_full_session_layout(self):
        path = self.write_fake()
        self.assertTrue((path / "meta.json").exists())
        self.assertTrue((path / "capture.jsonl").exists())
        self.assertEqual(sorted(os.listdir(path / "frames")),
                         ["000001.jpg", "000002.jpg", "000003.jpg"])

    def test_capture_jsonl_rows(self):
        path = self.write_fake()
        rows = [json.loads(l) for l in (path / "capture.jsonl").read_text().splitlines()]
        types = [r["type"] for r in rows]
        self.assertEqual(types, ["start", "frame", "event", "event", "frame",
                                 "event", "event", "event", "frame", "end"])
        frame = rows[1]
        self.assertEqual(frame["file"], "frames/000001.jpg")
        self.assertNotIn("jpeg", frame)  # raw bytes never hit the index
        event = rows[2]
        self.assertEqual(event["kind"], "mouse_down")
        self.assertEqual(event["x"], 100)

    def test_meta_contents(self):
        path = self.write_fake()
        meta = json.loads((path / "meta.json").read_text())
        self.assertEqual(meta["window"]["app"], "Safari")
        self.assertEqual(meta["stats"]["frames"], 3)
        self.assertEqual(meta["stats"]["events"], 5)
        self.assertEqual(meta["stopped_by"], "user")
        self.assertEqual(meta["duration_s"], 4.0)

    def test_permissions_owner_only(self):
        path = self.write_fake()
        cap_mode = oct(os.stat(path / "capture.jsonl").st_mode & 0o777)
        meta_mode = oct(os.stat(path / "meta.json").st_mode & 0o777)
        frame_mode = oct(os.stat(path / "frames" / "000001.jpg").st_mode & 0o777)
        dir_mode = oct(os.stat(path).st_mode & 0o777)
        self.assertEqual(cap_mode, "0o600")
        self.assertEqual(meta_mode, "0o600")
        self.assertEqual(frame_mode, "0o600")
        self.assertEqual(dir_mode, "0o700")

    def test_no_title_in_frame_files(self):
        path = self.write_fake()
        for name in os.listdir(path / "frames"):
            self.assertRegex(name, r"^\d{6}\.jpg$")

    def test_unique_dirs_for_same_title(self):
        p1 = self.write_fake()
        p2 = self.write_fake()
        self.assertNotEqual(p1, p2)
        self.assertTrue(p1.exists() and p2.exists())

    def test_abort_removes_everything(self):
        writer = EpisodeWriter(root=self.root, title="cancel me")
        for msg in list(fake_session())[:4]:
            writer.handle(msg)
        path = writer.path
        writer.abort()
        self.assertFalse(path.exists())

    def test_load_and_list(self):
        path = self.write_fake()
        meta, rows = load_episode(path)
        self.assertEqual(meta["stats"]["events"], 5)
        self.assertEqual(len(rows), 10)
        eps = list_episodes(self.root)
        self.assertEqual(eps[0], path)

    def test_slug(self):
        self.assertEqual(slug("Update a Founder's Website!"), "update-a-founder-s-website")
        self.assertEqual(slug(""), "episode")
        self.assertLessEqual(len(slug("x" * 100)), 40)


class TestErrors(unittest.TestCase):
    def test_error_message_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            writer = EpisodeWriter(root=tmp, title="t")
            writer.handle({"type": "error", "message": "capture failed"})
            path = writer.finalize()
            meta = json.loads((path / "meta.json").read_text())
            self.assertEqual(meta["errors"], ["capture failed"])


if __name__ == "__main__":
    unittest.main()
