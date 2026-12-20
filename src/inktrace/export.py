"""Dataset export: validated episodes -> portable dataset directory.

Layout:
  <dataset>/
    manifest.json     provenance, splits, stats, redaction flags
    images/<episode-slug>-NNNNNN.jpg
    grounding.jsonl   (image, target description) -> normalized point [+ bbox]
    sft.jsonl         (instruction, history, observation) -> next action [+ post_image]
    dpo.jsonl         (instruction, history, image) -> chosen vs rejected [corrections]

Splits are deterministic: hashing the episode name assigns train/eval, so
re-exporting the same episodes never reshuffles them.
"""
import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from .episode import DEFAULT_ROOT, episode_tags, list_episodes, load_episode, mkdir_private, normalize_tags
from .validate import load_valid_trace

DATASET_ROOT = Path.home() / ".inktrace" / "datasets"
HISTORY_LIMIT = 20


class ExportProblem(Exception):
    pass


def split_for(episode_name, eval_fraction):
    """Deterministic train/eval assignment stable across re-exports."""
    digest = hashlib.sha256(episode_name.encode()).hexdigest()
    return "eval" if int(digest[:8], 16) / 0xFFFFFFFF < eval_fraction else "train"


def redact_input(inp):
    """Replace exact typed text with a length placeholder for shareable datasets."""
    out = dict(inp)
    if "text" in out:
        out["text"] = "<typed:%d>" % len(inp["text"])
    return out


def action_output(row, redact=False):
    """Canonical action object a CU model would learn to emit."""
    inp = redact_input(row["input"]) if redact else row["input"]
    act = row["action"]
    if act in ("click", "double_click"):
        body = {"action": act, "x": inp.get("x_rel"), "y": inp.get("y_rel")}
    elif act == "drag":
        body = {"action": "drag", "x": inp.get("x_rel"), "y": inp.get("y_rel"),
                "x2": inp.get("x2_rel"), "y2": inp.get("y2_rel")}
    elif act == "type":
        body = {"action": "type", "text": inp.get("text", "")}
    elif act == "keypress":
        mods = inp.get("flags") or []
        body = {"action": "keypress", "key": inp.get("key"), "modifiers": mods}
    else:
        body = {"action": "scroll", "x": inp.get("x_rel"), "y": inp.get("y_rel"),
                "dx": inp.get("dx", 0), "dy": inp.get("dy", 0)}
    if row.get("target"):
        body["target"] = row["target"]
    if inp.get("app"):
        body["app"] = inp["app"]
    return body


def history_lines(rows, upto, redact=False):
    """Compact past-action strings for context, most recent last."""
    out = []
    for row in rows[max(0, upto - HISTORY_LIMIT):upto]:
        act = action_output(row, redact=redact)
        compact = {k: v for k, v in act.items() if v not in (None, [], "")}
        out.append(json.dumps(compact, separators=(",", ":")))
    return out


def image_export_name(episode_slug, frame_ref):
    return "%s-%s" % (episode_slug, Path(frame_ref).name)


def _dpo_compatible(orig_action, chosen_action):
    if orig_action == chosen_action:
        return True
    return {orig_action, chosen_action} <= {"click", "double_click"}


def export_dataset(episodes, name, out_root=None, formats=("grounding", "sft", "dpo"),
                   redact=False, eval_fraction=0.1):
    """Export validated episodes into a portable dataset directory."""
    if not name or not all(c.isalnum() or c in "-_" for c in name):
        raise ExportProblem("Dataset name must be alphanumeric plus - or _.")
    if not episodes:
        raise ExportProblem("No episodes selected.")
    if not isinstance(eval_fraction, (int, float)) or not (0.0 <= eval_fraction <= 1.0):
        raise ExportProblem("eval_fraction must be between 0.0 and 1.0.")

    # Fail-closed validation before touching any existing dataset directory.
    validated = []
    for ep in episodes:
        ep = Path(ep)
        if not (ep / "meta.json").exists():
            raise ExportProblem("Not an episode directory: %s" % ep)
        rows, source, errors = load_valid_trace(ep)
        if errors:
            raise ExportProblem("Episode %s failed validation:\n  %s" % (ep.name, "\n  ".join(errors[:8])))
        meta, _ = load_episode(ep)
        validated.append((ep, meta, rows, source))

    out_root = mkdir_private(Path(out_root) if out_root else DATASET_ROOT)
    dest = out_root / name
    staging = Path(tempfile.mkdtemp(prefix=".%s.tmp-" % name, dir=out_root))
    os.chmod(staging, 0o700)
    (staging / "images").mkdir(mode=0o700)
    os.chmod(staging / "images", 0o700)

    manifest = {"name": name, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "inktrace_trace_version": 1, "redact_text": redact,
                "eval_fraction": eval_fraction, "formats": list(formats),
                "episodes": [], "stats": {"grounding": 0, "grounding_with_bbox": 0, "sft": 0,
                                          "dpo": 0, "episodes": 0, "train_episodes": 0,
                                          "eval_episodes": 0, "check_passed": 0, "check_failed": 0,
                                          "inkling_rows": 0, "mechanical_rows": 0,
                                          "human_rows": 0, "skipped_rows": 0}}
    grounding_rows, sft_rows, dpo_rows = [], [], []

    try:
        for ep, meta, rows, source in validated:
            slug = ep.name
            split = split_for(slug, eval_fraction)
            manifest["stats"]["episodes"] += 1
            manifest["stats"][split + "_episodes"] += 1

            # copy referenced images so exported datasets never mutate raw episode frames
            refs = set()
            for row in rows:
                refs.update(f for f in (row.get("pre_frame"), row.get("post_frame")) if f)
            copied = {}
            for ref in sorted(refs):
                src = ep / ref
                img_name = image_export_name(slug, ref)
                target = staging / "images" / img_name
                shutil.copyfile(src, target)
                os.chmod(target, 0o600)
                copied[ref] = "images/" + img_name

            kept = []
            for idx, row in enumerate(rows):
                usable = (row["review_state"] != "rejected" and row.get("pre_frame") in copied)
                if not usable:
                    manifest["stats"]["skipped_rows"] += 1
                    continue
                ls = row["label_source"]
                key = {"inkling": "inkling_rows", "mechanical": "mechanical_rows"}.get(ls, "human_rows")
                manifest["stats"][key] += 1
                kept.append((idx, row))
                if "grounding" in formats and row["action"] in ("click", "double_click") and row.get("target"):
                    inp = row["input"]
                    if inp.get("windowed") and inp.get("x_rel") is not None:
                        g_row = {
                            "image": copied[row["pre_frame"]],
                            "target": row["target"],
                            "x": inp["x_rel"], "y": inp["y_rel"],
                            "episode": slug, "step": row["step"], "split": split,
                            "label_source": ls,
                        }
                        if inp.get("bbox_rel"):
                            g_row["bbox"] = inp["bbox_rel"]
                            manifest["stats"]["grounding_with_bbox"] += 1
                        ax = inp.get("ax") if isinstance(inp.get("ax"), dict) else None
                        if ax and ax.get("role"):
                            g_row["ax_role"] = ax["role"]
                        grounding_rows.append(g_row)
                        manifest["stats"]["grounding"] += 1
            if "sft" in formats:
                instruction = meta.get("title", "complete the task")
                kept_rows = [r for _, r in kept]
                for pos, row in enumerate(kept_rows):
                    inp = row["input"]
                    s_row = {
                        "episode": slug, "step": row["step"], "split": split,
                        "instruction": instruction,
                        "image": copied[row["pre_frame"]],
                        "post_image": copied.get(row.get("post_frame")),
                        "history": history_lines(kept_rows, pos, redact=redact),
                        "output": action_output(row, redact=redact),
                        "t_ms": row["t_ms"], "label_source": row["label_source"],
                    }
                    if inp.get("bbox_rel"):
                        s_row["target_bbox"] = inp["bbox_rel"]
                    if row.get("intent"):
                        s_row["intent"] = row["intent"]
                    if row.get("effect"):
                        s_row["effect"] = row["effect"]
                    if row.get("evidence"):
                        s_row["evidence"] = row["evidence"]
                    if row.get("error_visible") is not None:
                        s_row["error_visible"] = row["error_visible"]
                    if row.get("correction_of") is not None:
                        s_row["correction_of"] = row["correction_of"]
                    sft_rows.append(s_row)
                    manifest["stats"]["sft"] += 1
            if "dpo" in formats:
                instruction = meta.get("title", "complete the task")
                kept_rows = [r for _, r in kept]
                by_step = {r["step"]: (pos, r) for pos, r in enumerate(kept_rows)}
                for row in kept_rows:
                    orig_step = row.get("correction_of")
                    if orig_step not in by_step:
                        continue
                    orig_pos, orig = by_step[orig_step]
                    if not _dpo_compatible(orig["action"], row["action"]):
                        continue
                    pair = {
                        "episode": slug, "split": split, "instruction": instruction,
                        "rejected_step": orig["step"], "chosen_step": row["step"],
                        "image": copied[orig["pre_frame"]],
                        "history": history_lines(kept_rows, orig_pos, redact=redact),
                        "chosen": action_output(row, redact=redact),
                        "rejected": action_output(orig, redact=redact),
                        "recovery_image": copied[row["pre_frame"]],
                        "recovery_post_image": copied.get(row.get("post_frame")),
                        "label_source": row["label_source"],
                    }
                    err = next((r for r in kept_rows
                                if orig["step"] < r["step"] < row["step"] and r.get("error_visible")), None)
                    if err:
                        if err.get("post_frame") in copied:
                            pair["error_image"] = copied[err["post_frame"]]
                        if err.get("effect"):
                            pair["error_effect"] = err["effect"]
                    dpo_rows.append(pair)
                    manifest["stats"]["dpo"] += 1
            ep_entry = {
                "episode": slug, "split": split, "rows": len(rows), "exported_rows": len(kept),
                "trace_source": source, "title": meta.get("title"),
                "completion": _completion(ep),
            }
            tags = episode_tags(meta)
            if tags:
                ep_entry["tags"] = tags
            chk = meta.get("check")
            if isinstance(chk, dict) and "passed" in chk:
                ep_entry["check"] = chk
                manifest["stats"]["check_passed" if chk["passed"] else "check_failed"] += 1
            manifest["episodes"].append(ep_entry)

        if "grounding" in formats:
            _write_jsonl(staging / "grounding.jsonl", grounding_rows)
        if "sft" in formats:
            _write_jsonl(staging / "sft.jsonl", sft_rows)
        if "dpo" in formats:
            _write_jsonl(staging / "dpo.jsonl", dpo_rows)
        manifest_path = staging / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.chmod(manifest_path, 0o600)

        backup = None
        if dest.exists():
            backup = Path(tempfile.mkdtemp(prefix=".%s.old-" % name, dir=out_root))
            backup.rmdir()
            os.replace(dest, backup)
        try:
            os.replace(staging, dest)
        except Exception:
            if backup and backup.exists():
                os.replace(backup, dest)
            raise
        if backup and backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return dest, manifest


def _completion(episode_path):
    annot = Path(episode_path) / "annotation.json"
    if annot.exists():
        try:
            return json.loads(annot.read_text()).get("completion")
        except ValueError:
            pass
    return None


def _write_jsonl(path, rows):
    with open(path, "x", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
    os.chmod(path, 0o600)


def resolve_episodes(names, root=None, all_episodes=False, tag=None,
                     only_reviewed=False, only_passed=False):
    """Explicit paths, filtered annotated episodes, or latest episode."""
    want_tags = normalize_tags(tag)
    filtered = bool(all_episodes or want_tags or only_reviewed or only_passed)
    if names:
        eps = [Path(n) for n in names]
    else:
        eps = list_episodes(Path(root) if root else DEFAULT_ROOT)
        if not eps:
            raise ExportProblem("No episodes yet. Record something first.")
        if not filtered:
            return [eps[0]]
        eps = [p for p in eps if (p / "trace.reviewed.jsonl").exists() or (p / "trace.inkling.jsonl").exists()]
    if only_reviewed:
        eps = [p for p in eps if (p / "trace.reviewed.jsonl").exists()]
    if want_tags or only_passed:
        want_set = set(want_tags)
        matched = []
        for p in eps:
            try:
                meta, _ = load_episode(p)
            except OSError:
                continue
            if want_set and not (want_set <= set(episode_tags(meta))):
                continue
            if only_passed and not (isinstance(meta.get("check"), dict) and meta["check"].get("passed") is True):
                continue
            matched.append(p)
        eps = matched
    if not eps:
        parts = []
        if want_tags:
            parts.append("tag(s) %s" % ",".join(want_tags))
        if only_reviewed:
            parts.append("reviewed")
        if only_passed:
            parts.append("check passed")
        detail = (" matching " + ", ".join(parts)) if parts else ""
        raise ExportProblem("No annotated episodes found%s." % detail)
    return eps
