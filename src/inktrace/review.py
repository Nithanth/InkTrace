"""Fast terminal review pass: confirm, edit, or reject trace labels.

Writes trace.reviewed.jsonl (0600), which validate, verify, trace, and export
all prefer over trace.inkling.jsonl.
"""
import json
import os
import sys
from pathlib import Path

from .validate import load_valid_trace


def _format_step(row):
    inp = row.get("input") or {}
    act = row["action"]
    if act in ("click", "double_click") and inp.get("x_rel") is not None:
        desc = "%s (%d%%,%d%%)" % (act, 100 * inp["x_rel"], 100 * inp["y_rel"])
    elif act == "drag" and inp.get("x_rel") is not None and inp.get("x2_rel") is not None:
        desc = "drag (%d%%,%d%%)→(%d%%,%d%%)" % (
            100 * inp["x_rel"], 100 * inp["y_rel"], 100 * inp["x2_rel"], 100 * inp["y2_rel"])
    elif act == "type":
        desc = "type %d chars" % len(inp.get("text", ""))
    elif act == "keypress":
        mods = "+".join(inp.get("flags") or [])
        k = inp.get("key", "?")
        desc = "keypress " + ((mods + "+" + k) if mods else k)
    else:
        desc = act
    app = inp.get("app")
    prefix = "[%s] " % app if app else ""
    flags = []
    if row.get("error_visible"):
        flags.append("error visible")
    if row.get("correction_of"):
        flags.append("corrects step %d" % row["correction_of"])
    if inp.get("windowed") is False:
        flags.append("outside window")
    extra = ("  (" + ", ".join(flags) + ")") if flags else ""
    return "  step %d · %.1fs · %s%s%s" % (row["step"], row["t_ms"] / 1000, prefix, desc, extra)


def review_episode(episode_path, all_steps=False, prompt_fn=input):
    """Interactive review over low-confidence/mechanical rows (or --all)."""
    episode_path = Path(episode_path)
    rows, source, errors = load_valid_trace(episode_path)
    if errors:
        raise ValueError("\n  ".join(errors[:6]))

    if all_steps:
        targets = rows
    else:
        targets = [r for r in rows if r.get("confidence") in ("low", "mechanical")
                   or (r.get("input") or {}).get("windowed") is False]
        if not targets:
            return None, {"accepted": 0, "edited": 0, "rejected": 0, "total": len(rows)}

    counts = {"accepted": 0, "edited": 0, "rejected": 0, "total": len(rows)}
    print("\n  Reviewing %s (%d of %d steps, source: %s)" % (episode_path.name, len(targets), len(rows), source))
    print("  [Enter] accept   [e] edit   [x] reject (drop from export)   [q] save & quit\n")

    for row in targets:
        print(_format_step(row))
        print("    target: %s" % (row.get("target") or "—"))
        print("    effect: %s" % (row.get("effect") or "—"))
        choice = prompt_fn("  choice [Enter/e/x/q]: ").strip().lower()
        if choice == "q":
            break
        if choice == "x":
            row["review_state"] = "rejected"
            counts["rejected"] += 1
        elif choice == "e":
            new_t = prompt_fn("    new target (blank keeps current): ").strip()
            new_e = prompt_fn("    new effect (blank keeps current): ").strip()
            if new_t:
                row["target"] = new_t[:160]
            if new_e:
                row["effect"] = new_e[:160]
            row["review_state"] = "edited"
            row["label_source"] = "human"
            row["confidence"] = "high"
            counts["edited"] += 1
        else:
            row["review_state"] = "accepted"
            if row["label_source"] == "inkling":
                row["label_source"] = "hybrid"
            counts["accepted"] += 1
        print("")

    out = episode_path / "trace.reviewed.jsonl"
    out.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows), encoding="utf-8")
    os.chmod(out, 0o600)
    return out, counts
