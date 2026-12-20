"""Visual grounding verification: HTML contact sheet of clicks overlaid on pre-frames.

Crosshairs are pure HTML/CSS positioned at the normalized click coordinates — if the
capture coordinate math is right, every crosshair sits exactly on the control the
user clicked. This is the fastest possible way to check grounding quality by eye.
"""
import html
import json
import os
from pathlib import Path

from .episode import load_episode


def load_trace_rows(episode_path):
    episode_path = Path(episode_path)
    for name in ("trace.reviewed.jsonl", "trace.inkling.jsonl"):
        path = episode_path / name
        if path.exists():
            return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()], name
    return [], None


CARD = """
<div class="card">
  <div class="head">step {step} · {action} · {conf} · target: {target}</div>
  <div class="pair">
    <div class="frame">
      <div class="tag">before</div>
      <img src="{pre}">
      {crosshair}
    </div>
    <div class="frame">
      <div class="tag">after</div>
      <img src="{post}">
    </div>
  </div>
  <div class="meta">effect: {effect}{extra}</div>
</div>
"""

CROSSHAIR = """
      <div class="ch" style="left:{x}%;top:{y}%"><div class="ring"></div><div class="dot"></div></div>
"""

BBOX = """
      <div class="bbox" style="left:{x}%;top:{y}%;width:{w}%;height:{h}%"></div>
"""

DRAG_SVG = """
      <svg class="drag" viewBox="0 0 100 100" preserveAspectRatio="none">
        <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#0a84ff" stroke-width="0.6" stroke-dasharray="1.5,1" />
      </svg>
      <div class="ch" style="left:{x2}%;top:{y2}%"><div class="dot end"></div></div>
"""

PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>inktrace verify · {name}</title>
<style>
  body {{ font-family: -apple-system, sans-serif; background: #1c1c1e; color: #eee; margin: 24px; }}
  h1 {{ font-size: 18px; }} .sub {{ color: #999; font-size: 13px; margin-bottom: 20px; }}
  .card {{ background: #2c2c2e; border-radius: 10px; padding: 14px; margin-bottom: 20px; }}
  .head {{ font-size: 13px; font-weight: 600; margin-bottom: 8px; }}
  .pair {{ display: flex; gap: 10px; }}
  .frame {{ position: relative; flex: 1; }}
  .frame img {{ width: 100%; border-radius: 6px; display: block; }}
  .tag {{ position: absolute; top: 6px; left: 6px; background: rgba(0,0,0,.65); font-size: 11px;
          padding: 2px 7px; border-radius: 4px; }}
  .ch {{ position: absolute; width: 0; height: 0; }}
  .ring {{ position: absolute; left: -13px; top: -13px; width: 26px; height: 26px;
           border: 2.5px solid #ff3b30; border-radius: 50%; box-shadow: 0 0 4px #000; }}
  .dot {{ position: absolute; left: -3px; top: -3px; width: 6px; height: 6px;
          background: #ff3b30; border-radius: 50%; }}
  .dot.end {{ background: #0a84ff; left: -4px; top: -4px; width: 8px; height: 8px; box-shadow: 0 0 3px #000; }}
  .bbox {{ position: absolute; border: 2px dashed #30d158; background: rgba(48,209,88,.10);
           border-radius: 3px; pointer-events: none; box-sizing: border-box; }}
  .drag {{ position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }}
  .meta {{ margin-top: 8px; font-size: 12px; color: #bbb; }}
  .warn {{ color: #ff9f0a; }}
  .ax {{ color: #30d158; }}
</style></head><body>
<h1>inktrace verify · {name}</h1>
<div class="sub">{n_clicks} pointer actions with overlays · {source} · red crosshair = click/drag start · green box = AX element bbox · blue = drag end</div>
{cards}
</body></html>
"""


def render_verify(episode_path):
    """Write verify.html into the episode dir. Returns (path, n_click_cards)."""
    episode_path = Path(episode_path)
    meta, _ = load_episode(episode_path)
    rows, source = load_trace_rows(episode_path)
    if not rows:
        raise FileNotFoundError("no trace found — annotate first")
    cards = []
    for row in rows:
        if row["action"] not in ("click", "double_click", "drag"):
            continue
        inp = row.get("input") or {}
        x, y = inp.get("x_rel"), inp.get("y_rel")
        if x is None or not row.get("pre_frame"):
            continue
        overlay = ""
        bbox = inp.get("bbox_rel")
        if isinstance(bbox, list) and len(bbox) == 4:
            overlay += BBOX.format(x=bbox[0] * 100, y=bbox[1] * 100,
                                   w=(bbox[2] - bbox[0]) * 100, h=(bbox[3] - bbox[1]) * 100)
        if row["action"] == "drag" and inp.get("x2_rel") is not None and inp.get("y2_rel") is not None:
            overlay += DRAG_SVG.format(x1=x * 100, y1=y * 100,
                                       x2=inp["x2_rel"] * 100, y2=inp["y2_rel"] * 100)
        overlay += CROSSHAIR.format(x=x * 100, y=y * 100)
        extra = ""
        ax = inp.get("ax") if isinstance(inp.get("ax"), dict) else None
        if ax and ax.get("role"):
            extra += ' <span class="ax">[%s]</span>' % html.escape(ax["role"])
        if row.get("error_visible"):
            extra += ' <span class="warn">[error visible]</span>'
        if row.get("correction_of"):
            extra += " [corrects step %d]" % row["correction_of"]
        if not inp.get("windowed", True):
            extra += ' <span class="warn">[outside window bounds]</span>'
        cards.append(CARD.format(
            step=row["step"], action=row["action"], conf=row.get("confidence", "?"),
            target=html.escape(row.get("target") or "—"),
            pre=html.escape(row["pre_frame"]),
            post=html.escape(row.get("post_frame") or row["pre_frame"]),
            crosshair=overlay,
            effect=html.escape(row.get("effect") or "—"), extra=extra))
    out = episode_path / "verify.html"
    out.write_text(PAGE.format(name=html.escape(episode_path.name), n_clicks=len(cards),
                               source=html.escape(source or "?"), cards="".join(cards)), encoding="utf-8")
    os.chmod(out, 0o600)
    return out, len(cards)
