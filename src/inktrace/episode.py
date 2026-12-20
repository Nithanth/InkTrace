"""Episode storage: one directory per recording, append-safe, local-only.

Layout:
  <episode>/
    meta.json          session + window metadata, capture stats
    capture.jsonl      frame index + input events, one object per line
    frames/NNNNNN.jpg  window frames referenced by capture.jsonl
"""
import json
import os
import re
from datetime import datetime
from pathlib import Path

DEFAULT_ROOT = Path.home() / ".inktrace" / "episodes"


def mkdir_private(path):
    """Create directory and any missing parents with 0700 permissions."""
    path = Path(path)
    missing = []
    cur = path
    while not cur.exists():
        missing.append(cur)
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    for d in reversed(missing):
        d.mkdir(mode=0o700, exist_ok=True)
        os.chmod(d, 0o700)
    return path


def slug(text, fallback="episode"):
    text = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return text[:40] or fallback


def normalize_tags(raw):
    """Normalize a string or iterable of tag strings into a deduped list."""
    if not raw:
        return []
    items = [raw] if isinstance(raw, str) else raw
    out = []
    for item in items:
        if not item:
            continue
        for part in str(item).split(","):
            t = part.strip()
            if t and t not in out:
                out.append(t)
    return out


def episode_tags(meta):
    """Return normalized tag list for an episode meta dict (supports legacy `tag`)."""
    if not isinstance(meta, dict):
        return []
    raw = []
    if meta.get("tags"):
        raw.extend(normalize_tags(meta["tags"]))
    if meta.get("tag"):
        raw.extend(normalize_tags(meta["tag"]))
    return normalize_tags(raw)


class EpisodeWriter:
    """Demultiplexes helper messages into frame files, index rows and events."""

    def __init__(self, root=None, title=None, tag=None, tags=None):
        root = mkdir_private(Path(root) if root else DEFAULT_ROOT)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        base = "%s-%s" % (stamp, slug(title))
        path, n = root / base, 1
        while path.exists():
            n += 1
            path = root / ("%s-%d" % (base, n))
        path.mkdir(mode=0o700)
        os.chmod(path, 0o700)
        (path / "frames").mkdir(mode=0o700)
        os.chmod(path / "frames", 0o700)
        self.path = path
        self.meta = {"title": title or "Untitled session", "created": datetime.now().isoformat(timespec="seconds"),
                     "inktrace_version": 1}
        norm_tags = normalize_tags(tags) + normalize_tags(tag)
        norm_tags = normalize_tags(norm_tags)
        if norm_tags:
            self.meta["tags"] = norm_tags
        self.stats = {"frames": 0, "events": 0, "bytes": 0}
        self._capture = open(path / "capture.jsonl", "x", encoding="utf-8", buffering=1)
        os.chmod(path / "capture.jsonl", 0o600)

    def _row(self, obj):
        self._capture.write(json.dumps(obj, separators=(",", ":")) + "\n")

    def handle(self, msg):
        """Consume one decoded helper message. Returns a short status string or None."""
        kind = msg.get("type")
        if kind == "start":
            self.meta["window"] = msg.get("window")
            self.meta["fps"] = msg.get("fps")
            self.meta["start_t"] = msg.get("t", 0)
            self._row({k: msg[k] for k in ("type", "t") if k in msg})
            return "start"
        if kind == "frame":
            seq = msg["seq"]
            import base64
            data = base64.b64decode(msg["jpeg"], validate=True)
            name = "%06d.jpg" % seq
            frame_path = self.path / "frames" / name
            frame_path.write_bytes(data)
            os.chmod(frame_path, 0o600)
            self._row({"type": "frame", "seq": seq, "t": msg["t"],
                       "file": "frames/" + name, "w": msg.get("w"), "h": msg.get("h")})
            self.stats["frames"] += 1
            self.stats["bytes"] += len(data)
            return "frame"
        if kind == "event":
            row = {k: v for k, v in msg.items() if k != "type"}
            row = dict(row, type="event")
            self._row(row)
            self.stats["events"] += 1
            return "event"
        if kind == "error":
            self.meta.setdefault("errors", []).append(str(msg.get("message", "unknown"))[:200])
            return "error"
        if kind == "end":
            self._row({"type": "end", "t": msg.get("t")})
            return "end"
        return None

    def finalize(self, duration_s=None, stopped_by=None, check=None):
        if duration_s is not None:
            self.meta["duration_s"] = round(duration_s, 2)
        if stopped_by:
            self.meta["stopped_by"] = stopped_by
        if check is not None:
            self.meta["check"] = check
        self.meta["stats"] = self.stats
        self._capture.close()
        meta_path = self.path / "meta.json"
        meta_path.write_text(json.dumps(self.meta, indent=2) + "\n", encoding="utf-8")
        os.chmod(meta_path, 0o600)
        return self.path

    def abort(self):
        """Discard the episode entirely (user cancel or fatal capture error)."""
        import shutil
        try:
            self._capture.close()
        except Exception:
            pass
        shutil.rmtree(self.path, ignore_errors=True)


def load_episode(path):
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    rows = []
    cap = path / "capture.jsonl"
    if cap.exists():
        for line in cap.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return meta, rows


def list_episodes(root=None):
    root = Path(root) if root else DEFAULT_ROOT
    if not root.exists():
        return []
    return sorted((p for p in root.iterdir() if (p / "meta.json").exists()),
                  key=lambda p: p.name, reverse=True)
