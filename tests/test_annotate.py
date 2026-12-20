import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from inktrace.annotate import annotate_episode, parse_labels, parse_recon, describe_action
from inktrace.episode import EpisodeWriter

JPEG = "fakejpegbytes"


def make_episode(root):
    """Episode: click field, type 'A7', click save, retype 'A07', click save."""
    writer = EpisodeWriter(root=root, title="form test")
    writer.handle({"type": "start", "t": 0.0, "fps": 2.0,
                   "window": {"i": 0, "app": "Safari", "title": "T", "x": 0, "y": 0, "w": 1000, "h": 800}})
    import base64
    jpeg = base64.b64encode(JPEG.encode()).decode()
    for seq, t in ((1, 0.4), (2, 1.0), (3, 2.0), (4, 3.0), (5, 4.0), (6, 5.0), (7, 6.0)):
        writer.handle({"type": "frame", "seq": seq, "t": t, "w": 1000, "h": 800, "jpeg": jpeg})
    seq = 0

    def ev(t, kind, **kw):
        nonlocal seq
        seq += 1
        return dict({"type": "event", "seq": seq, "t": t, "kind": kind}, **kw)

    events = (
        [ev(1.1, "mouse_down", x=500, y=400, button="left"), ev(1.2, "mouse_up", x=500, y=400, button="left"),
         ev(1.6, "key_down", keycode=0, chars="A", flags=[]), ev(1.8, "key_down", keycode=0, chars="7", flags=[]),
         ev(2.5, "mouse_down", x=500, y=600, button="left"), ev(2.6, "mouse_up", x=500, y=600, button="left"),
         ev(3.5, "mouse_down", x=500, y=400, button="left"), ev(3.6, "mouse_up", x=500, y=400, button="left"),
         ev(4.1, "key_down", keycode=0, chars="A", flags=[]), ev(4.2, "key_down", keycode=0, chars="0", flags=[]),
         ev(4.3, "key_down", keycode=0, chars="7", flags=[]),
         ev(5.2, "mouse_down", x=500, y=600, button="left"), ev(5.3, "mouse_up", x=500, y=600, button="left")]
    )
    for e in events:
        writer.handle(e)
    writer.handle({"type": "end", "t": 6.5})
    return writer.finalize(duration_s=6.5, stopped_by="user")


def label_payload(actions):
    targets = {1: "code field", 2: "code field", 3: "save button", 4: "code field",
               5: "code field", 6: "save button"}
    return json.dumps({"actions": [
        {"step": a, "target": targets.get(a, "control"), "intent": "edit the form",
         "effect": "field content changed", "evidence": "field shows new value",
         "error_visible": a == 3, "confidence": "high"} for a in actions]})


def fake_send(messages, schema, timeout=240):
    content = messages[0]["content"]
    if "numbered action sequence" in content:
        return json.dumps({"corrections": [{"step": 5, "corrects": 2}],
                           "summary": "User corrected a rejected code and saved.",
                           "completion": "complete"})
    import re
    steps = [int(m) for m in re.findall(r"^(\d+)\.", content, re.M)]
    return label_payload(steps)


def make_malformed_then_ok():
    state = {"n": 0}

    def send(messages, schema, timeout=240):
        if "numbered action sequence" in messages[0]["content"]:
            return fake_send(messages, schema)
        state["n"] += 1
        if state["n"] == 1:
            return "not json at all"
        return fake_send(messages, schema)

    return send


def fake_send_always_bad(messages, schema, timeout=240):
    if "numbered action sequence" in messages[0]["content"]:
        return fake_send(messages, schema)
    return "{{{"


class TestParsing(unittest.TestCase):
    def test_parse_labels_valid(self):
        labels = parse_labels(label_payload([1, 2]), {1, 2})
        self.assertEqual(labels[1]["target"], "code field")
        self.assertTrue(labels[1]["confidence"] == "high")

    def test_parse_labels_rejects_missing_step(self):
        with self.assertRaises(ValueError):
            parse_labels(label_payload([1]), {1, 2})

    def test_parse_labels_rejects_unknown_step(self):
        with self.assertRaises(ValueError):
            parse_labels(label_payload([1, 99]), {1})

    def test_parse_rejects_non_string_output(self):
        with self.assertRaises(ValueError):
            parse_labels(None, {1})
        with self.assertRaises(ValueError):
            parse_recon(None, 3)

    def test_parse_recon_validates_references(self):
        out = parse_recon(json.dumps({"corrections": [
            {"step": 5, "corrects": 2}, {"step": 2, "corrects": 9}, {"step": 1, "corrects": 1}],
            "summary": "s", "completion": "complete"}), 6)
        self.assertEqual(out["corrections"], {5: 2})

    def test_describe_action_shape(self):
        a = {"step": 1, "action": "click",
             "input": {"x_rel": 0.5, "y_rel": 0.75},
             "pre_frame": "frames/000001.jpg", "post_frame": "frames/000002.jpg"}
        text = describe_action(a, {"frames/000001.jpg": 1, "frames/000002.jpg": 2})
        self.assertIn("click at (50%, 75%)", text)
        self.assertIn("before=image1 after=image2", text)

    def test_describe_type_hides_characters(self):
        a = {"step": 2, "action": "type", "input": {"text": "secret"},
             "pre_frame": "f", "post_frame": "g"}
        text = describe_action(a, {"f": 1, "g": 2})
        self.assertNotIn("secret", text)
        self.assertIn("typed 6 characters", text)

    def test_describe_outside_window_click(self):
        a = {"step": 9, "action": "click",
             "input": {"x_rel": 1.31, "y_rel": 0.90, "windowed": False},
             "pre_frame": "f", "post_frame": "g"}
        text = describe_action(a, {"f": 1, "g": 2})
        self.assertIn("OUTSIDE the recorded window", text)
        self.assertNotIn("131%", text)

    def test_describe_drag_and_ax_role_hides_title(self):
        a = {"step": 3, "action": "drag",
             "input": {"x_rel": 0.2, "y_rel": 0.3, "x2_rel": 0.7, "y2_rel": 0.3,
                       "windowed": True,
                       "ax": {"role": "AXSlider", "title": "Private User Label"}},
             "pre_frame": "f", "post_frame": "g"}
        text = describe_action(a, {"f": 1, "g": 2})
        self.assertIn("dragged from (20%, 30%) to (70%, 30%)", text)
        self.assertIn("OS role: AXSlider", text)
        self.assertNotIn("Private User Label", text)


class TestAnnotateEpisode(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = make_episode(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_full_annotation(self):
        trace_path, info = annotate_episode(self.path, send=fake_send, check_model=False, quiet=True)
        self.assertTrue(trace_path.exists())
        rows = [json.loads(l) for l in trace_path.read_text().splitlines()]
        # click, type, click, click, type, click = 6 actions
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0]["action"], "click")
        self.assertEqual(rows[1]["action"], "type")
        self.assertEqual(rows[1]["input"]["text"], "A7")
        self.assertEqual(rows[4]["input"]["text"], "A07")
        # correction link: step 5 corrects step 2
        self.assertEqual(rows[4]["correction_of"], 2)
        self.assertEqual(rows[4]["label_source"], "inkling")
        # error visible on first save click (step 3)
        self.assertTrue(rows[2]["error_visible"])
        self.assertEqual(info["completion"], "complete")
        self.assertEqual(info["labeled"], 6)
        # frames paired and files exist
        for row in rows:
            self.assertTrue((self.path / row["pre_frame"]).exists())
        # permissions
        import os
        self.assertEqual(oct(os.stat(trace_path).st_mode & 0o777), "0o600")

    def test_retry_after_malformed(self):
        _, info = annotate_episode(self.path, send=make_malformed_then_ok(),
                                   check_model=False, quiet=True)
        self.assertEqual(info["labeled"], 6)
        self.assertEqual(info["warnings"], [])

    def test_force_warns_if_reviewed_trace_exists(self):
        annotate_episode(self.path, send=fake_send, check_model=False, quiet=True)
        (self.path / "trace.reviewed.jsonl").write_text(
            (self.path / "trace.inkling.jsonl").read_text(), encoding="utf-8")
        _, info = annotate_episode(self.path, send=fake_send, check_model=False, quiet=True, force=True)
        self.assertTrue(any("trace.reviewed.jsonl" in w for w in info["warnings"]))

    def test_mechanical_fallback_when_model_fails(self):
        _, info = annotate_episode(self.path, send=fake_send_always_bad, check_model=False, quiet=True)
        self.assertEqual(info["labeled"], 0)
        self.assertTrue(info["warnings"])
        rows = [json.loads(l) for l in (self.path / "trace.inkling.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 6)  # rows still valid
        self.assertTrue(all(r["label_source"] == "mechanical" for r in rows))
        self.assertTrue(all(r["confidence"] == "mechanical" for r in rows))
        self.assertIsNone(rows[0]["target"])

    def test_trace_file_is_exclusive_and_force_is_atomic(self):
        annotate_episode(self.path, send=fake_send, check_model=False, quiet=True)
        orig = (self.path / "trace.inkling.jsonl").read_text()
        with self.assertRaises(FileExistsError):
            annotate_episode(self.path, send=fake_send, check_model=False, quiet=True)
        # Failed --force run must preserve existing trace on disk
        def boom(*a, **kw):
            raise RuntimeError("network down")
        with self.assertRaises(RuntimeError):
            annotate_episode(self.path, send=boom, check_model=False, quiet=True, force=True)
        self.assertEqual((self.path / "trace.inkling.jsonl").read_text(), orig)
        # Successful --force replaces cleanly
        annotate_episode(self.path, send=fake_send, check_model=False, quiet=True, force=True)
        self.assertTrue((self.path / "trace.inkling.jsonl").exists())

    def test_exact_text_not_in_model_prompt(self):
        seen = []

        def spying_send(messages, schema, timeout=240):
            seen.append(messages[0]["content"])
            return fake_send(messages, schema)

        annotate_episode(self.path, send=spying_send, check_model=False, quiet=True)
        label_prompts = [c for c in seen if "numbered action sequence" not in c]
        for prompt in label_prompts:
            self.assertNotIn("A07", prompt)
            self.assertNotIn("A7", prompt.replace("A07", ""))


if __name__ == "__main__":
    unittest.main()
