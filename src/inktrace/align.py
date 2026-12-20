"""Align raw input events into semantic-ready actions with pre/post frames.

Pure functions over capture.jsonl rows — no macOS or model dependencies.

Pipeline:
  raw events -> grouped actions (click, double_click, drag, type, keypress, scroll)
  actions    -> paired with pre/post frames by timestamp
  coords     -> normalized to window-relative [0, 1] using meta window bounds
"""

CLICK_GAP_S = 0.6
CLICK_DIST_PX = 12
DRAG_MAX_S = 15.0
DOUBLE_CLICK_GAP_S = 0.5
TYPE_GAP_S = 1.2
SCROLL_GAP_S = 0.8
SETTLE_S = 0.4
AX_MAX_AREA_FRAC = 0.8

SPECIAL_KEYS = {
    36: "return", 48: "tab", 53: "escape", 51: "backspace", 117: "delete",
    123: "left", 124: "right", 125: "down", 126: "up",
    115: "home", 119: "end", 116: "page_up", 121: "page_down",
    49: "space",
    0: "a", 1: "s", 2: "d", 3: "f", 4: "h", 5: "g", 6: "z", 7: "x", 8: "c", 9: "v",
    11: "b", 12: "q", 13: "w", 14: "e", 15: "r", 16: "y", 17: "t", 31: "o", 32: "u",
    34: "i", 35: "p", 37: "l", 38: "j", 40: "k", 45: "n", 46: "m",
    18: "1", 19: "2", 20: "3", 21: "4", 23: "5", 22: "6", 26: "7", 28: "8", 25: "9", 29: "0",
    24: "=", 27: "-", 30: "]", 33: "[", 39: "'", 41: ";", 42: "\\", 43: ",", 44: "/", 47: ".", 50: "`",
}


def _key_name(ev):
    code = ev.get("keycode")
    if code in SPECIAL_KEYS:
        return SPECIAL_KEYS[code]
    chars = ev.get("chars") or ""
    if len(chars) == 1 and chars.isprintable() and chars != " ":
        return chars.lower()
    return "keycode-%s" % code


def _dist(a, b):
    return ((a.get("x", 0) - b.get("x", 0)) ** 2 + (a.get("y", 0) - b.get("y", 0)) ** 2) ** 0.5


def _is_printable(ev):
    chars = ev.get("chars") or ""
    flags = ev.get("flags") or []
    return (len(chars) == 1 and (chars.isprintable() or chars == " ") and
            "cmd" not in flags and "ctrl" not in flags)


def group_actions(events):
    """Group raw input events into actions. Input: event rows sorted by time."""
    # flags-only events are already folded into key_down flags; drop them before
    # grouping so releasing Shift/Option doesn't split typing bursts or clicks.
    events = sorted(
        (e for e in events if e.get("type") == "event" and e.get("kind") != "flags"),
        key=lambda e: e.get("t", 0),
    )
    actions = []
    consumed = set()
    i = 0
    while i < len(events):
        if i in consumed:
            i += 1
            continue
        ev = events[i]
        kind = ev.get("kind")

        if kind == "mouse_down" and ev.get("button") == "left":
            refs = [ev["seq"]]
            t_end = ev["t"]
            action_name = "click"
            inp = {"x": ev.get("x"), "y": ev.get("y"), "button": "left"}
            k = i + 1
            while k < len(events) and events[k].get("kind") == "scroll":
                k += 1
            if k < len(events) and k not in consumed and events[k].get("kind") == "mouse_up":
                up = events[k]
                dt = up["t"] - ev["t"]
                dist = _dist(up, ev)
                if dt <= CLICK_GAP_S and dist <= CLICK_DIST_PX and k == i + 1:
                    refs.append(up["seq"])
                    t_end = up["t"]
                    consumed.add(k)
                elif up.get("button", "left") == "left" and dt <= DRAG_MAX_S and dist > CLICK_DIST_PX:
                    refs.append(up["seq"])
                    t_end = up["t"]
                    action_name = "drag"
                    inp["x2"] = up.get("x")
                    inp["y2"] = up.get("y")
                    consumed.add(k)
            if ev.get("app"):
                inp["app"] = ev["app"]
            if isinstance(ev.get("ax"), dict) and ev["ax"]:
                inp["ax"] = ev["ax"]
            actions.append({"action": action_name, "t_start": ev["t"], "t_end": t_end,
                            "event_refs": refs, "input": inp})
        elif kind == "mouse_down":
            btn = ev.get("button", "?")
            refs = [ev["seq"]]
            t_end = ev["t"]
            if (i + 1 < len(events) and (i + 1) not in consumed
                    and events[i + 1].get("kind") == "mouse_up"
                    and events[i + 1].get("button") == btn
                    and events[i + 1]["t"] - ev["t"] <= CLICK_GAP_S
                    and _dist(events[i + 1], ev) <= CLICK_DIST_PX):
                refs.append(events[i + 1]["seq"])
                t_end = events[i + 1]["t"]
                consumed.add(i + 1)
            inp = {"x": ev.get("x"), "y": ev.get("y"), "button": btn}
            if ev.get("app"):
                inp["app"] = ev["app"]
            if isinstance(ev.get("ax"), dict) and ev["ax"]:
                inp["ax"] = ev["ax"]
            actions.append({"action": "click", "t_start": ev["t"], "t_end": t_end,
                            "event_refs": refs, "input": inp})
        elif kind == "key_down":
            if _is_printable(ev):
                text = ""
                refs = []
                t_start = ev["t"]
                t_end = ev["t"]
                j = i
                while j < len(events):
                    kev = events[j]
                    if kev.get("kind") != "key_down" or kev["t"] - t_end > TYPE_GAP_S:
                        break
                    if _is_printable(kev):
                        text += kev["chars"]
                        refs.append(kev["seq"])
                        t_end = kev["t"]
                        j += 1
                    elif kev.get("keycode") == 51 and not (kev.get("flags") or []) and text:
                        text = text[:-1]
                        refs.append(kev["seq"])
                        t_end = kev["t"]
                        j += 1
                    else:
                        break
                if text:
                    inp = {"text": text}
                    if ev.get("app"):
                        inp["app"] = ev["app"]
                    action = {"action": "type", "t_start": t_start, "t_end": t_end,
                              "event_refs": refs, "input": inp}
                    actions.append(action)
                i = j - 1
            else:
                inp = {"key": _key_name(ev), "flags": ev.get("flags") or []}
                if ev.get("app"):
                    inp["app"] = ev["app"]
                actions.append({"action": "keypress", "t_start": ev["t"], "t_end": ev["t"],
                                "event_refs": [ev["seq"]], "input": inp})
        elif kind == "scroll":
            refs = [ev["seq"]]
            dx, dy = ev.get("dx", 0), ev.get("dy", 0)
            t_end = ev["t"]
            j = i + 1
            while j < len(events) and events[j].get("kind") == "scroll" and events[j]["t"] - t_end <= SCROLL_GAP_S:
                refs.append(events[j]["seq"])
                dx += events[j].get("dx", 0)
                dy += events[j].get("dy", 0)
                t_end = events[j]["t"]
                j += 1
            inp = {"x": ev.get("x"), "y": ev.get("y"), "dx": dx, "dy": dy}
            if ev.get("app"):
                inp["app"] = ev["app"]
            actions.append({"action": "scroll", "t_start": ev["t"], "t_end": t_end,
                            "event_refs": refs, "input": inp})
            i = j - 1
        # flags-only events are folded into key_down flags; skip standalone
        i += 1

    # merge double clicks
    merged = []
    for a in actions:
        if (merged and a["action"] == "click" and merged[-1]["action"] == "click"
                and a["input"].get("button") == "left" and merged[-1]["input"].get("button") == "left"
                and a["t_start"] - merged[-1]["t_end"] <= DOUBLE_CLICK_GAP_S
                and abs(a["input"].get("x", 0) - merged[-1]["input"].get("x", 0)) <= CLICK_DIST_PX
                and abs(a["input"].get("y", 0) - merged[-1]["input"].get("y", 0)) <= CLICK_DIST_PX):
            prev = merged[-1]
            prev["action"] = "double_click"
            prev["t_end"] = a["t_end"]
            prev["event_refs"] += a["event_refs"]
        else:
            merged.append(a)
    return merged


def pair_frames(actions, frames, settle=SETTLE_S):
    """Attach pre_frame/post_frame file refs to each action, in place."""
    frames = sorted((f for f in frames if f.get("type") == "frame"), key=lambda f: f["t"])
    times = [f["t"] for f in frames]
    for idx, a in enumerate(actions):
        pre = None
        for k in range(len(times) - 1, -1, -1):
            if times[k] <= a["t_start"]:
                pre = frames[k]
                break
        post = None
        want = a["t_end"] + settle
        for k, t in enumerate(times):
            if t >= want:
                post = frames[k]
                break
        next_t = actions[idx + 1]["t_start"] if idx + 1 < len(actions) else None
        if next_t is not None and (post is None or post["t"] > next_t):
            between = [f for f in frames if a["t_end"] < f["t"] <= next_t]
            if between:
                post = between[-1]
        if post is None:
            later = [f for f in frames if f["t"] > a["t_end"]]
            post = later[0] if later else None
        a["pre_frame"] = pre.get("file") if pre else None
        a["post_frame"] = post.get("file") if post else None
    return actions


def normalize_coords(actions, window):
    """Add window-relative normalized coords (0–1), drag end coords, and AX bbox_rel."""
    if not window:
        return actions
    wx, wy = window.get("x", 0), window.get("y", 0)
    ww, wh = max(window.get("w", 1), 1), max(window.get("h", 1), 1)
    for a in actions:
        inp = a["input"]
        x, y = inp.get("x"), inp.get("y")
        if x is None or y is None:
            continue
        rx, ry = (x - wx) / ww, (y - wy) / wh
        inp["x_rel"] = round(rx, 4)
        inp["y_rel"] = round(ry, 4)
        inp["windowed"] = bool(0 <= rx <= 1 and 0 <= ry <= 1)
        x2, y2 = inp.get("x2"), inp.get("y2")
        if x2 is not None and y2 is not None:
            inp["x2_rel"] = round((x2 - wx) / ww, 4)
            inp["y2_rel"] = round((y2 - wy) / wh, 4)
        ax = inp.get("ax")
        bbox = ax.get("bbox") if isinstance(ax, dict) else None
        if isinstance(bbox, list) and len(bbox) == 4 and bbox[2] > 0 and bbox[3] > 0:
            bx1 = max(0.0, (bbox[0] - wx) / ww)
            by1 = max(0.0, (bbox[1] - wy) / wh)
            bx2 = min(1.0, (bbox[0] + bbox[2] - wx) / ww)
            by2 = min(1.0, (bbox[1] + bbox[3] - wy) / wh)
            area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            if bx2 > bx1 and by2 > by1 and area <= AX_MAX_AREA_FRAC:
                inp["bbox_rel"] = [round(bx1, 4), round(by1, 4), round(bx2, 4), round(by2, 4)]
    return actions


def build_actions(rows, window, settle=SETTLE_S):
    """Full alignment pipeline over capture rows + meta window."""
    events = [r for r in rows if r.get("type") == "event"]
    frames = [r for r in rows if r.get("type") == "frame"]
    actions = group_actions(events)
    pair_frames(actions, frames, settle=settle)
    normalize_coords(actions, window)
    for n, a in enumerate(actions, 1):
        a["step"] = n
    return actions
