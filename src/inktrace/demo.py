"""Synthetic demo episode: generated frames + scripted events through the real pipeline.

The story: user types an invalid review code (A7) and team (Oak), saves, sees the
validation error, returns to the field, corrects it to A07, saves successfully.
Exercises every action type plus the error/correction pattern InkTrace exists for.
"""
import base64
import subprocess
import tempfile
from pathlib import Path

from .capture import BIN_DIR, PKG_DIR, ROOT, Problem
from .episode import EpisodeWriter

DEMOGEN = BIN_DIR / "inktrace-demogen"
DEMOGEN_SRC = (ROOT / "capture" / "DemoGen.swift") if (ROOT / "capture" / "DemoGen.swift").exists() else (PKG_DIR / "swift" / "DemoGen.swift")

# frame time -> rendered state (2 fps timeline over an 8s episode)
TIMELINE = [
    (0.5, "empty"), (1.0, "empty"), (1.5, "empty"), (2.0, "a7"), (2.5, "a7"),
    (3.0, "a7"), (3.5, "a7"), (4.0, "oak"), (4.5, "oak"), (5.0, "err"),
    (5.5, "err"), (6.0, "err"), (6.5, "corrected"), (7.0, "corrected"),
    (7.5, "corrected"), (8.0, "saved"),
]


def build_demogen():
    if DEMOGEN.exists() and DEMOGEN.stat().st_mtime >= DEMOGEN_SRC.stat().st_mtime:
        return
    DEMOGEN.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    result = subprocess.run(["xcrun", "swiftc", "-O", str(DEMOGEN_SRC), "-o", str(DEMOGEN)],
                            capture_output=True, text=True)
    if result.returncode or not DEMOGEN.exists():
        raise Problem("Could not build demo generator:\n" + (result.stderr or "")[:300])


def render_states():
    build_demogen()
    with tempfile.TemporaryDirectory(prefix="inktrace-demo-") as tmp:
        result = subprocess.run([str(DEMOGEN), tmp], capture_output=True, text=True)
        if result.stdout.strip() != "ok":
            raise Problem("Demo frame generation failed.")
        return {p.stem: p.read_bytes() for p in Path(tmp).glob("*.jpg")}


def script_events():
    """Realistic input event stream for the correction story."""
    events = []
    seq = 0

    def ev(t, kind, **kw):
        nonlocal seq
        seq += 1
        events.append(dict({"type": "event", "seq": seq, "t": t, "kind": kind}, **kw))

    def click(t, x, y):
        ev(t, "mouse_down", x=x, y=y, button="left")
        ev(t + 0.09, "mouse_up", x=x, y=y, button="left")

    def type_text(t, text):
        for i, ch in enumerate(text):
            ev(t + i * 0.14, "key_down", keycode=0, chars=ch, flags=[])

    click(1.0, 500, 250)          # focus code field
    type_text(1.4, "A7")          # invalid code
    click(2.6, 500, 367)          # focus team field
    type_text(3.1, "Oak")
    click(4.2, 315, 438)          # save -> validation error
    click(5.4, 500, 250)          # return to code field
    ev(5.8, "key_down", keycode=51, chars="", flags=[])   # clear A7
    ev(5.95, "key_down", keycode=51, chars="", flags=[])
    type_text(6.1, "A07")         # corrected code
    click(7.2, 315, 438)          # save -> success
    return events


def create_demo_episode(root=None, title="correct a rejected review code"):
    """Build a synthetic episode through the real EpisodeWriter path. Returns path."""
    states = render_states()
    writer = EpisodeWriter(root=root, title=title)
    writer.handle({"type": "start", "t": 0.0, "fps": 2.0,
                   "window": {"i": 0, "app": "DemoBrowser", "title": "InkTrace demo form",
                              "x": 0, "y": 0, "w": 1000, "h": 800}})
    for seq, (t, state) in enumerate(TIMELINE, 1):
        writer.handle({"type": "frame", "seq": seq, "t": t, "w": 1000, "h": 800,
                       "jpeg": base64.b64encode(states[state]).decode()})
    for event in script_events():
        writer.handle(event)
    writer.handle({"type": "end", "t": 8.2})
    return writer.finalize(duration_s=8.2, stopped_by="user")
