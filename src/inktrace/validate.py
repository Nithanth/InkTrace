"""Strict validation for canonical trace rows (trace v1).

Nothing reaches a dataset unless every row in every episode passes.
"""
import json
import math
from pathlib import Path

ACTIONS = ("click", "double_click", "drag", "type", "keypress", "scroll")
CONFIDENCE = ("high", "low", "mechanical")
LABEL_SOURCE = ("inkling", "mechanical", "human", "hybrid")
REVIEW_STATE = ("unreviewed", "accepted", "edited", "rejected")

KEYS = {"v", "step", "t_ms", "t_end_ms", "action", "input", "pre_frame", "post_frame",
        "event_refs", "target", "intent", "effect", "evidence", "error_visible",
        "correction_of", "confidence", "label_source", "review_state"}


def _valid_coord(val, windowed):
    if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
        return False
    lo, hi = (-50, 50) if windowed is False else (-2, 3)
    return lo <= val <= hi


def validate_row(row, n_rows):
    errors = []
    extra = set(row) - KEYS
    missing = KEYS - set(row)
    if extra:
        errors.append("extra keys: " + ",".join(sorted(extra)))
    if missing:
        errors.append("missing keys: " + ",".join(sorted(missing)))
        return errors  # shape too broken for deeper checks
    if row["v"] != 1:
        errors.append("v must be 1")
    step = row["step"]
    if type(step) is not int or not 1 <= step <= n_rows:
        errors.append("step out of range")
    if type(row["t_ms"]) is not int or row["t_ms"] < 0:
        errors.append("t_ms must be a non-negative int")
    if type(row["t_end_ms"]) is not int or row["t_end_ms"] < row["t_ms"]:
        errors.append("t_end_ms before t_ms")
    if row["action"] not in ACTIONS:
        errors.append("unknown action")
    if not isinstance(row["input"], dict):
        errors.append("input must be an object")
    else:
        inp = row["input"]
        windowed = inp.get("windowed")
        if row["action"] in ("click", "double_click", "drag", "scroll"):
            for key in ("x_rel", "y_rel"):
                if key in inp and not _valid_coord(inp[key], windowed):
                    errors.append(key + " out of sane range")
        if row["action"] == "drag":
            for key in ("x2_rel", "y2_rel"):
                if key in inp and not _valid_coord(inp[key], windowed):
                    errors.append(key + " out of sane range")
            if "x2" not in inp and "x2_rel" not in inp:
                errors.append("drag action needs end coordinates")
        if "bbox_rel" in inp:
            b = inp["bbox_rel"]
            if (not isinstance(b, list) or len(b) != 4
                    or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in b)
                    or not (0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1)):
                errors.append("bbox_rel must be [x1,y1,x2,y2] in [0,1]")
        if row["action"] == "type" and not isinstance(inp.get("text"), str):
            errors.append("type action needs input.text")
        if row["action"] == "keypress" and not inp.get("key"):
            errors.append("keypress action needs input.key")
    if not isinstance(row["event_refs"], list) or not row["event_refs"]:
        errors.append("event_refs must be a nonempty list")
    for key in ("pre_frame", "post_frame"):
        val = row[key]
        if val is not None and (not isinstance(val, str) or not val.startswith("frames/") or "/" in val[7:]):
            errors.append(key + " must be frames/<name> or null")
    if row["correction_of"] is not None:
        c = row["correction_of"]
        if type(c) is not int or not 1 <= c < step:
            errors.append("correction_of must be an earlier step")
    if row["error_visible"] is not None and type(row["error_visible"]) is not bool:
        errors.append("error_visible must be bool or null")
    if row["confidence"] not in CONFIDENCE:
        errors.append("bad confidence")
    if row["label_source"] not in LABEL_SOURCE:
        errors.append("bad label_source")
    if row["review_state"] not in REVIEW_STATE:
        errors.append("bad review_state")
    return errors


def validate_rows(rows):
    """Validate a whole trace: shape plus cross-row invariants. Returns error list."""
    errors = []
    if not rows:
        return ["empty trace"]
    steps = [r.get("step") for r in rows]
    if steps != list(range(1, len(rows) + 1)):
        errors.append("steps must be contiguous from 1")
    times = [r.get("t_ms", 0) for r in rows]
    if times != sorted(times):
        errors.append("t_ms must be nondecreasing")
    for i, row in enumerate(rows, 1):
        for err in validate_row(row, len(rows)):
            errors.append("step %d: %s" % (i, err))
    return errors


def validate_frame_refs(rows, episode_path):
    """Every referenced frame file must exist in the episode."""
    episode_path = Path(episode_path)
    missing = []
    for row in rows:
        for key in ("pre_frame", "post_frame"):
            ref = row.get(key)
            if ref and not (episode_path / ref).exists():
                missing.append("step %d: missing %s" % (row["step"], ref))
    return missing


def load_valid_trace(episode_path):
    """Load the best available trace (reviewed preferred). Returns (rows, source, errors)."""
    episode_path = Path(episode_path)
    reviewed = episode_path / "trace.reviewed.jsonl"
    inkling = episode_path / "trace.inkling.jsonl"
    path = reviewed if reviewed.exists() else inkling
    if not path.exists():
        return [], None, ["no trace file — run annotate first"]
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    errors = validate_rows(rows) + validate_frame_refs(rows, episode_path)
    return rows, path.name, errors
