import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from inktrace.annotate import annotate_episode
from inktrace.export import export_dataset, split_for, redact_input, resolve_episodes, ExportProblem
from inktrace.validate import validate_rows, validate_row, load_valid_trace
from test_annotate import make_episode, fake_send


def good_row(step=1, n=1):
    return {"v": 1, "step": step, "t_ms": 0, "t_end_ms": 100, "action": "click",
            "input": {"x": 500, "y": 400, "x_rel": 0.5, "y_rel": 0.5, "windowed": True},
            "pre_frame": "frames/000001.jpg", "post_frame": "frames/000002.jpg",
            "event_refs": [1, 2], "target": "save button", "intent": "save",
            "effect": "saved", "evidence": "banner", "error_visible": False,
            "correction_of": None, "confidence": "high", "label_source": "inkling",
            "review_state": "unreviewed"}


class TestValidation(unittest.TestCase):
    def test_good_row_passes(self):
        self.assertEqual(validate_row(good_row(), 1), [])

    def test_extra_keys_rejected(self):
        row = dict(good_row(), hack=True)
        errors = validate_row(row, 1)
        self.assertTrue(any("extra keys" in e for e in errors))

    def test_missing_keys_rejected(self):
        row = good_row()
        del row["target"]
        errors = validate_row(row, 1)
        self.assertTrue(any("missing keys" in e for e in errors))

    def test_correction_must_be_earlier(self):
        row = good_row(step=2)
        row["correction_of"] = 2
        errors = validate_row(row, 2)
        self.assertTrue(any("correction_of" in e for e in errors))

    def test_frame_ref_no_traversal(self):
        row = good_row()
        row["pre_frame"] = "frames/../secret"
        errors = validate_row(row, 1)
        self.assertTrue(any("pre_frame" in e for e in errors))

    def test_steps_must_be_contiguous(self):
        rows = [good_row(step=1, n=2), good_row(step=2, n=2)]
        rows[1]["step"] = 3
        errors = validate_rows(rows)
        self.assertTrue(any("contiguous" in e for e in errors))

    def test_times_nondecreasing(self):
        rows = [good_row(step=1, n=2), good_row(step=2, n=2)]
        rows[0]["t_ms"] = 500
        rows[1]["t_ms"] = 100
        errors = validate_rows(rows)
        self.assertTrue(any("nondecreasing" in e for e in errors))

    def test_sane_coord_range(self):
        row = good_row()
        row["input"]["x_rel"] = 99.0
        errors = validate_row(row, 1)
        self.assertTrue(any("x_rel" in e for e in errors))

        out_row = good_row()
        out_row["input"]["windowed"] = False
        out_row["input"]["x_rel"] = 4.9
        out_row["input"]["y_rel"] = -3.5
        self.assertEqual(validate_row(out_row, 1), [])

        nan_row = good_row()
        nan_row["input"]["x_rel"] = float("nan")
        self.assertTrue(any("x_rel" in e for e in validate_row(nan_row, 1)))

    def test_drag_and_bbox_validation(self):
        row = good_row()
        row["action"] = "drag"
        row["input"].update({"x2": 700, "y2": 400, "x2_rel": 0.7, "y2_rel": 0.5,
                             "bbox_rel": [0.4, 0.45, 0.6, 0.55]})
        self.assertEqual(validate_row(row, 1), [])
        bad = dict(row, input=dict(row["input"], bbox_rel=[0.6, 0.45, 0.4, 0.55]))
        self.assertTrue(any("bbox_rel" in e for e in validate_row(bad, 1)))


class TestExport(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ep = make_episode(self.root / "episodes")
        annotate_episode(self.ep, send=fake_send, check_model=False, quiet=True)

    def tearDown(self):
        self.tmp.cleanup()

    def export(self, **kw):
        out = self.root / "datasets"
        return export_dataset([self.ep], "testds", out_root=out, **kw)

    def test_full_export_layout(self):
        dest, manifest = self.export()
        self.assertTrue((dest / "manifest.json").exists())
        self.assertTrue((dest / "grounding.jsonl").exists())
        self.assertTrue((dest / "sft.jsonl").exists())
        images = os.listdir(dest / "images")
        self.assertTrue(images)
        self.assertTrue(all(name.startswith(self.ep.name + "-") for name in images))

    def test_grounding_rows_shape(self):
        dest, manifest = self.export()
        rows = [json.loads(l) for l in (dest / "grounding.jsonl").read_text().splitlines()]
        # clicks only: steps 1, 3, 4, 6 (not the two type actions)
        self.assertEqual(len(rows), 4)
        row = rows[0]
        self.assertTrue(row["image"].startswith("images/"))
        self.assertTrue((dest / row["image"]).exists())
        self.assertEqual(row["target"], "code field")
        self.assertEqual(row["x"], 0.5)
        self.assertIn(row["split"], ("train", "eval"))
        self.assertEqual(row["label_source"], "inkling")

    def test_sft_rows_shape(self):
        dest, manifest = self.export()
        rows = [json.loads(l) for l in (dest / "sft.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 6)
        first, second = rows[0], rows[1]
        self.assertEqual(first["history"], [])
        self.assertEqual(len(second["history"]), 1)
        self.assertEqual(first["output"]["action"], "click")
        self.assertEqual(second["output"]["action"], "type")
        self.assertEqual(second["output"]["text"], "A7")
        self.assertEqual(second["output"]["target"], "code field")
        self.assertTrue((dest / first["image"]).exists())

    def test_redaction(self):
        dest, manifest = self.export(redact=True)
        rows = [json.loads(l) for l in (dest / "sft.jsonl").read_text().splitlines()]
        type_rows = [r for r in rows if r["output"]["action"] == "type"]
        self.assertTrue(all(r["output"]["text"].startswith("<typed:") for r in type_rows))
        blob = (dest / "sft.jsonl").read_text()
        self.assertNotIn("A07", blob)
        self.assertTrue(manifest["redact_text"])

    def test_unredacted_by_default(self):
        dest, _ = self.export()
        blob = (dest / "sft.jsonl").read_text()
        self.assertIn("A07", blob)

    def test_split_deterministic(self):
        self.assertEqual(split_for("ep-a", 0.5), split_for("ep-a", 0.5))
        self.assertIn(split_for("ep-a", 0.1), ("train", "eval"))

    def test_split_partition(self):
        assignments = [split_for("ep-%d" % i, 0.3) for i in range(200)]
        evals = assignments.count("eval")
        self.assertTrue(20 < evals < 100)  # roughly 30%, definitely not 0 or all

    def test_reject_invalid_dataset_name(self):
        with self.assertRaises(ExportProblem):
            export_dataset([self.ep], "bad name!", out_root=self.root / "ds")

    def test_missing_trace_fails(self):
        ep2 = make_episode(self.root / "episodes")  # never annotated
        with self.assertRaises(ExportProblem):
            export_dataset([ep2], "testds2", out_root=self.root / "ds")

    def test_reexport_replaces_cleanly(self):
        dest1, _ = self.export()
        dest2, _ = self.export()
        self.assertEqual(dest1, dest2)
        rows = (dest2 / "sft.jsonl").read_text().splitlines()
        self.assertEqual(len(rows), 6)  # no duplication

    def test_resolve_latest_when_no_names(self):
        eps = resolve_episodes([], root=self.root / "episodes")
        self.assertEqual(len(eps), 1)
        self.assertEqual(eps[0], self.ep)

    def test_mechanical_rows_exported_with_provenance(self):
        from test_annotate import fake_send_always_bad
        ep3 = make_episode(self.root / "episodes")
        annotate_episode(ep3, send=fake_send_always_bad, check_model=False, quiet=True)
        dest, manifest = export_dataset([ep3], "mechds", out_root=self.root / "datasets")
        self.assertEqual(manifest["stats"]["mechanical_rows"], 6)
        rows = [json.loads(l) for l in (dest / "grounding.jsonl").read_text().splitlines()]
        self.assertTrue(all(r["label_source"] == "mechanical" for r in rows))
        # no semantic target on mechanical rows → grounding needs target, so skipped
        self.assertEqual(len(rows), 0)

    def test_validate_trace_prefers_reviewed(self):
        rows, source, errors = load_valid_trace(self.ep)
        self.assertEqual(source, "trace.inkling.jsonl")
        self.assertEqual(errors, [])
        self.assertEqual(len(rows), 6)

    def test_export_includes_post_image_bbox_and_drag(self):
        from inktrace.verify import render_verify
        trace_path = self.ep / "trace.inkling.jsonl"
        rows = [json.loads(l) for l in trace_path.read_text().splitlines()]
        rows[0]["input"]["bbox_rel"] = [0.45, 0.45, 0.55, 0.55]
        rows[0]["input"]["ax"] = {"role": "AXTextField"}
        rows[5]["action"] = "drag"
        rows[5]["input"].update({"x2": 700, "y2": 600, "x2_rel": 0.7, "y2_rel": 0.75})
        trace_path.write_text("".join(json.dumps(r) + "\n" for r in rows))

        dest, manifest = self.export()
        g_rows = [json.loads(l) for l in (dest / "grounding.jsonl").read_text().splitlines()]
        s_rows = [json.loads(l) for l in (dest / "sft.jsonl").read_text().splitlines()]
        self.assertEqual(g_rows[0]["bbox"], [0.45, 0.45, 0.55, 0.55])
        self.assertEqual(g_rows[0]["ax_role"], "AXTextField")
        self.assertEqual(manifest["stats"]["grounding_with_bbox"], 1)
        self.assertTrue((dest / s_rows[0]["post_image"]).exists())
        self.assertEqual(s_rows[0]["target_bbox"], [0.45, 0.45, 0.55, 0.55])
        self.assertEqual(s_rows[0]["intent"], "edit the form")
        self.assertEqual(s_rows[0]["evidence"], "field shows new value")
        self.assertEqual(s_rows[2]["error_visible"], True)
        self.assertEqual(s_rows[4]["correction_of"], 2)
        self.assertEqual(s_rows[5]["output"]["action"], "drag")
        self.assertEqual(s_rows[5]["output"]["x2"], 0.7)

        html_path, count = render_verify(self.ep)
        html_text = html_path.read_text()
        self.assertEqual(count, 4)
        self.assertIn('class="bbox"', html_text)
        self.assertIn('class="drag"', html_text)
        self.assertIn("[AXTextField]", html_text)

    def test_dpo_recovery_pair_and_redaction(self):
        # make_episode + fake_send has step 5 correcting step 2, with error_visible on step 3
        dest, manifest = self.export()
        self.assertTrue((dest / "dpo.jsonl").exists())
        self.assertEqual(manifest["stats"]["dpo"], 1)
        pairs = [json.loads(l) for l in (dest / "dpo.jsonl").read_text().splitlines()]
        self.assertEqual(len(pairs), 1)
        p = pairs[0]
        self.assertEqual(p["rejected_step"], 2)
        self.assertEqual(p["chosen_step"], 5)
        self.assertEqual(p["rejected"]["text"], "A7")
        self.assertEqual(p["chosen"]["text"], "A07")
        self.assertTrue((dest / p["image"]).exists())
        self.assertTrue((dest / p["recovery_image"]).exists())
        self.assertTrue((dest / p["error_image"]).exists())
        self.assertEqual(p["error_effect"], "field content changed")

        dest2, _ = self.export(redact=True)
        blob = (dest2 / "dpo.jsonl").read_text()
        self.assertNotIn("A07", blob)
        self.assertIn("<typed:3>", blob)

    def test_manifest_carries_check_stats_and_multi_tags(self):
        meta = json.loads((self.ep / "meta.json").read_text())
        meta["tags"] = ["form", "eval"]
        meta["check"] = {"cmd": "true", "exit_code": 0, "passed": True}
        (self.ep / "meta.json").write_text(json.dumps(meta))
        _, manifest = self.export()
        self.assertEqual(manifest["stats"]["check_passed"], 1)
        self.assertEqual(manifest["stats"]["check_failed"], 0)
        self.assertEqual(manifest["episodes"][0]["tags"], ["form", "eval"])
        self.assertTrue(manifest["episodes"][0]["check"]["passed"])

    def test_failed_export_preserves_existing_dataset_and_validates_eval_fraction(self):
        dest, _ = self.export()
        marker = dest / "manifest.json"
        before = marker.read_text()
        bad_ep = make_episode(self.root / "episodes")  # unannotated
        with self.assertRaises(ExportProblem):
            export_dataset([self.ep, bad_ep], "testds", out_root=self.root / "datasets")
        self.assertEqual(marker.read_text(), before)
        with self.assertRaises(ExportProblem):
            self.export(eval_fraction=1.5)

    def test_export_permissions_and_isolated_image_copies(self):
        dest, _ = self.export()
        self.assertEqual(oct(os.stat(dest / "manifest.json").st_mode & 0o777), "0o600")
        self.assertEqual(oct(os.stat(dest / "sft.jsonl").st_mode & 0o777), "0o600")
        imgs = sorted((dest / "images").iterdir())
        self.assertEqual(oct(os.stat(imgs[0]).st_mode & 0o777), "0o600")
        raw_frame = self.ep / "frames" / "000001.jpg"
        orig_bytes = raw_frame.read_bytes()
        imgs[0].write_bytes(b"mutated")
        self.assertEqual(raw_frame.read_bytes(), orig_bytes)

    def test_dpo_skips_incompatible_action_types(self):
        trace_path = self.ep / "trace.inkling.jsonl"
        rows = [json.loads(l) for l in trace_path.read_text().splitlines()]
        # Point step 5 (type) at step 1 (click) — incompatible action types must not emit a DPO pair
        rows[4]["correction_of"] = 1
        trace_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        _, manifest = self.export()
        self.assertEqual(manifest["stats"]["dpo"], 0)


if __name__ == "__main__":
    unittest.main()
