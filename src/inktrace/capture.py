"""Build and drive the inktrace-capture Swift helper."""
import json
import select
import subprocess
import sys
import threading
import time
from pathlib import Path

from .episode import EpisodeWriter, mkdir_private

ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = Path(__file__).resolve().parent
BIN_DIR = Path.home() / ".inktrace" / "bin"
SWIFT_SRC = (ROOT / "capture" / "Capture.swift") if (ROOT / "capture" / "Capture.swift").exists() else (PKG_DIR / "swift" / "Capture.swift")
HELPER = BIN_DIR / "inktrace-capture"
LIMIT_S = 180


class Problem(Exception):
    pass


def log(line="", **kw):
    print(line, file=sys.stderr, flush=True, **kw)


def build_helper(force=False):
    if HELPER.exists() and not force and HELPER.stat().st_mtime >= SWIFT_SRC.stat().st_mtime:
        return HELPER
    if not SWIFT_SRC.exists():
        raise Problem("Missing capture source: %s" % SWIFT_SRC)
    mkdir_private(HELPER.parent)
    log("  Building capture helper (swiftc -O)…")
    result = subprocess.run(["xcrun", "swiftc", "-O", str(SWIFT_SRC), "-o", str(HELPER)],
                            capture_output=True, text=True)
    if result.returncode or not HELPER.exists():
        detail = "\n".join((result.stderr or "").splitlines()[:6])
        raise Problem("Swift build failed. Install Command Line Tools (xcode-select --install).\n" + detail)
    return HELPER


def run_helper(args, timeout=20):
    proc = subprocess.run([str(HELPER)] + args, capture_output=True, text=True, timeout=timeout)
    line = proc.stdout.strip().splitlines()
    if not line:
        raise Problem("Capture helper produced no output.")
    return json.loads(line[0])


def list_targets():
    build_helper()
    msg = run_helper(["list"])
    if "error" in msg or msg.get("type") == "error":
        raise Problem(msg.get("message", "Could not list displays/windows."))
    return msg.get("displays", []), msg.get("windows", [])


def pick_target(displays, windows):
    log("\n  Select a screen or window to record. Recordings stay local under ~/.inktrace.")
    items = []
    if displays:
        log("\n  Screens (all apps, menus, fullscreen Spaces):")
        for d in displays:
            items.append(("display", d["i"], d))
            log("  %2d   %-18s %s" % (len(items), d.get("app", "Display")[:18], (d.get("title") or "")[:52]))
    if windows:
        log("\n  Single windows:")
        for w in windows:
            items.append(("window", w["i"], w))
            log("  %2d   %-18s %s" % (len(items), w.get("app", "App")[:18], (w.get("title") or "")[:52]))
    log("\n  Number to begin · Return cancels   ")
    choice = input().strip()
    if not choice:
        raise KeyboardInterrupt
    if not choice.isdecimal() or not 1 <= int(choice) <= len(items):
        raise Problem("Choose one of the listed numbers. Nothing recorded.")
    return items[int(choice) - 1]


def run_check(cmd, timeout=30):
    """Run a deterministic end-state verification command. Never raises."""
    try:
        res = subprocess.run(["/bin/sh", "-c", cmd], capture_output=True, text=True, timeout=timeout)
        out = ((res.stdout or "") + (res.stderr or "")).strip()[:200]
        body = {"cmd": cmd, "exit_code": res.returncode, "passed": res.returncode == 0}
        if out:
            body["output"] = out
        return body
    except subprocess.TimeoutExpired:
        return {"cmd": cmd, "exit_code": -1, "passed": False, "output": "timed out after %ds" % timeout}
    except OSError as exc:
        return {"cmd": cmd, "exit_code": -1, "passed": False, "output": str(exc)[:200]}


def record(title=None, root=None, fps=2.0, screen=False, tag=None, check=None, chooser=pick_target):
    """Interactive capture. Returns the finalized episode path."""
    if not screen and not sys.stdin.isatty():
        raise Problem("Start recording in an interactive terminal (or pass --screen to capture the main display).")
    displays, windows = list_targets()
    if screen:
        if not displays:
            raise Problem("No displays found. Grant Screen Recording to your terminal, reopen it, retry.")
        kind, index, target = "display", displays[0]["i"], displays[0]
    else:
        if not displays and not windows:
            raise Problem("No capturable displays or windows found.")
        kind, index, target = chooser(displays, windows)
    app = target.get("app", "Screen" if kind == "display" else "App")

    target_id = target.get("id")
    if kind == "display":
        if target_id is not None:
            cmd = [str(HELPER), "capture", "display-id", str(target_id), str(fps)]
        else:
            cmd = [str(HELPER), "capture", "display", str(index), str(fps)]
    elif target_id is not None:
        cmd = [str(HELPER), "capture", "window-id", str(target_id), str(fps)]
    else:
        cmd = [str(HELPER), "capture", str(index), str(fps)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    writer = EpisodeWriter(root=root, title=title or (app + " session"), tags=tag)
    state = {"error": None, "done": threading.Event()}

    def reader():
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if msg.get("type") == "error" and state["error"] is None:
                state["error"] = msg.get("message", "capture error")
            status = writer.handle(msg)
            if status == "end":
                state["done"].set()
        state["done"].set()

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    log("\n  Recording %s · ⌃⌥⌘S or Return here to stop · Ctrl+C discards · %ds max" % (app, LIMIT_S))
    start = time.monotonic()
    stopped_by = "user"
    try:
        while time.monotonic() - start < LIMIT_S and not state["done"].is_set():
            wait = max(0.1, min(1.0, start + LIMIT_S - time.monotonic()))
            if sys.stdin.isatty() and select.select([sys.stdin], [], [], wait)[0]:
                sys.stdin.readline()
                break
            elif not sys.stdin.isatty():
                state["done"].wait(timeout=wait)
            elapsed = time.monotonic() - start
            log("\r  ●  %02d:%02d   %d frames  ·  %d input events    " %
                (int(elapsed) // 60, int(elapsed) % 60, writer.stats["frames"], writer.stats["events"]), end="")
        else:
            stopped_by = "limit" if not state["done"].is_set() else "hotkey"
    except KeyboardInterrupt:
        log("\n  Discarded. No episode saved.")
        writer.abort()
        proc.terminate()
        raise
    duration = time.monotonic() - start
    if not state["done"].is_set() and proc.poll() is None:
        try:
            proc.stdin.write("stop\n")
            proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
    try:
        proc.stdin.close()
    except (BrokenPipeError, OSError):
        pass
    state["done"].wait(timeout=5)
    if proc.poll() is None:
        proc.terminate()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()
    thread.join(timeout=3)
    log("")

    if state["error"] and writer.stats["frames"] == 0:
        writer.abort()
        raise Problem(state["error"])
    check_result = run_check(check) if check else None
    path = writer.finalize(duration_s=duration, stopped_by=stopped_by, check=check_result)
    if state["error"]:
        log("  Warning: " + state["error"])
    return path
