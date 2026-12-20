"""InkTrace command line interface."""
import argparse
import json
import sys
from pathlib import Path

from . import capture as cap
from . import annotate as annot
from . import config as cfg_mod
from . import ollama as ol
from .episode import DEFAULT_ROOT, episode_tags, list_episodes, load_episode


def log(line="", **kw):
    print(line, file=sys.stderr, flush=True, **kw)


def cmd_record(args):
    path = cap.record(title=args.title, root=args.root, fps=args.fps, screen=args.screen,
                      tag=args.tag, check=args.check)
    meta, rows = load_episode(path)
    stats = meta.get("stats", {})
    print("\n  Episode saved:  %s" % path)
    print("  %d frames  ·  %d input events  ·  %.0fs  ·  %.1f MB" % (
        stats.get("frames", 0), stats.get("events", 0),
        meta.get("duration_s", 0), stats.get("bytes", 0) / 1e6))
    chk = meta.get("check")
    if isinstance(chk, dict):
        verdict = "PASS" if chk.get("passed") else ("FAIL (exit %s)" % chk.get("exit_code"))
        print("  Check: %s  (%s)" % (verdict, chk.get("cmd", "")))
    print("\n  Next: inktrace annotate")
    return 0


def cmd_episodes(args):
    eps = list_episodes(args.root)
    if not eps:
        print("  No episodes yet. Try  inktrace record")
        return 0
    for p in eps[:20]:
        meta, _ = load_episode(p)
        stats = meta.get("stats", {})
        status = "✓" if (p / "trace.reviewed.jsonl").exists() else ("·" if (p / "trace.inkling.jsonl").exists() else " ")
        tags = episode_tags(meta)
        tag = (" [%s]" % ", ".join(tags)) if tags else ""
        chk = meta.get("check")
        chk_s = ("  check:PASS" if chk.get("passed") else "  check:FAIL") if isinstance(chk, dict) else ""
        print("  %s %-46s %4d frames  %4d events  %s%s%s" % (
            status, p.name, stats.get("frames", 0), stats.get("events", 0), meta.get("title", "")[:26], tag, chk_s))
    return 0


def cmd_show(args):
    root = Path(args.root) if args.root else DEFAULT_ROOT
    if args.episode:
        path = Path(args.episode)
    else:
        eps = list_episodes(root)
        if not eps:
            print("  No episodes yet. Try  inktrace record")
            return 1
        path = eps[0]
    meta, rows = load_episode(path)
    print("  " + meta.get("title", "episode"))
    win = meta.get("window") or {}
    tags = episode_tags(meta)
    tag_s = (" · [%s]" % ", ".join(tags)) if tags else ""
    print("  %s · %s · %ss%s" % (win.get("app", "?"), path.name, meta.get("duration_s", "?"), tag_s))
    chk = meta.get("check")
    if isinstance(chk, dict):
        verdict = "PASS" if chk.get("passed") else ("FAIL (exit %s)" % chk.get("exit_code"))
        print("  check: %s (%s)" % (verdict, chk.get("cmd", "")))
    events = [r for r in rows if r.get("type") == "event"]
    frames = [r for r in rows if r.get("type") == "frame"]
    print("  %d frames · %d input events\n" % (len(frames), len(events)))
    counts = {}
    for e in events:
        counts[e.get("kind", "?")] = counts.get(e.get("kind", "?"), 0) + 1
    for kind, n in sorted(counts.items()):
        print("    %-12s %d" % (kind, n))
    if args.jsonl:
        for r in rows:
            sys.stdout.write(json.dumps(r, separators=(",", ":")) + "\n")
    return 0


def _resolve_episode(args):
    if getattr(args, "episode", None):
        return Path(args.episode)
    eps = list_episodes(Path(args.root) if getattr(args, "root", None) else DEFAULT_ROOT)
    if not eps:
        raise cap.Problem("No episodes yet. Try  inktrace record")
    return eps[0]


def cmd_config(args):
    action = getattr(args, "config_action", None)
    if action == "local":
        endpoint = (getattr(args, "endpoint", None) or ol.DEFAULT_ENDPOINT).rstrip("/")
        try:
            host, port, _ = ol.parse_endpoint(endpoint)
        except ol.OllamaProblem as exc:
            raise cap.Problem(str(exc))
        if host not in ol.LOOPBACK_HOSTS:
            raise cap.Problem("`config local` only allows loopback addresses (127.0.0.1 / localhost). Use `config remote` for cloud endpoints.")
        provider = getattr(args, "provider", None) or ("ollama" if (not getattr(args, "endpoint", None) or port == 11434) else "openai")
        if provider == "openai" and not args.model:
            raise cap.Problem("Pass --model when configuring a custom local server (e.g. mlx-vlm, LM Studio, local vLLM).")
        cur = cfg_mod.load_config()
        cur.update({"mode": "local", "provider": provider, "endpoint": endpoint,
                    "model": args.model or None})
        path = cfg_mod.save_config(cur)
        print("  Config saved (%s): mode=local · provider=%s · endpoint=%s · model=%s" % (
            path, cur["provider"], cur["endpoint"], cur["model"] or "auto"))
        return 0
    if action == "remote":
        if not args.endpoint or not args.model:
            raise cap.Problem("remote config requires --endpoint and --model")
        # Auto-pick openai provider for https APIs or when an API key is supplied
        provider = args.provider or ("openai" if (args.api_key or args.endpoint.startswith("https://")) else "ollama")
        cur = cfg_mod.load_config()
        cur.update({
            "mode": "remote",
            "provider": provider,
            "endpoint": args.endpoint.rstrip("/"),
            "model": args.model,
            "api_key": args.api_key if args.api_key is not None else cur.get("api_key"),
        })
        path = cfg_mod.save_config(cur)
        print("  Config saved (%s): mode=remote · provider=%s · endpoint=%s · model=%s · key=%s" % (
            path, cur["provider"], cur["endpoint"], cur["model"], cfg_mod.mask_secret(cur.get("api_key")) or "(env)"))
        return 0
    if action == "reset":
        path = cfg_mod.save_config(dict(cfg_mod.DEFAULTS))
        print("  Config reset to local defaults (%s)." % path)
        return 0
    cur = cfg_mod.load_config()
    print("  Config: %s\n" % cfg_mod.CONFIG_PATH)
    print("    mode      %s" % cur.get("mode", "local"))
    print("    provider  %s" % cur.get("provider", "ollama"))
    print("    endpoint  %s" % (cur.get("endpoint") or ol.DEFAULT_ENDPOINT))
    print("    model     %s" % (cur.get("model") or "(auto-detect)"))
    print("    api_key   %s" % (cfg_mod.mask_secret(cur.get("api_key")) or "(from INKTRACE_API_KEY env)"))
    print("\n  Switch modes:")
    print("    inktrace config local [--model MODEL] [--endpoint http://127.0.0.1:PORT]")
    print("    inktrace config remote --endpoint URL --model MODEL [--api-key KEY]")
    return 0


def cmd_annotate(args):
    path = _resolve_episode(args)
    if (path / "trace.inkling.jsonl").exists() and not args.force:
        raise cap.Problem("Already annotated. Use --force to re-annotate.")
    try:
        rt = cfg_mod.resolve_runtime(args)
        ol.require_allowed(rt["endpoint"], rt["allow_remote"], rt["provider"])
        model = ol.resolve_model(rt["model"], endpoint=rt["endpoint"]) if rt["provider"] == "ollama" else rt["model"]
        if not model:
            raise cap.Problem("Model required for this endpoint (pass --model or run `inktrace config`).")
        host = ol.parse_endpoint(rt["endpoint"])[0]
        log("  Annotating (%s · %s · %s)…" % (rt["mode"], host, model))
        trace_path, info = annot.annotate_episode(
            path, model=model, provider=rt["provider"], endpoint=rt["endpoint"],
            allow_remote=rt["allow_remote"], api_key=rt["api_key"], force=args.force)
    except ol.OllamaProblem as exc:
        raise cap.Problem(str(exc))
    print("\n  Trace written:  %s" % trace_path)
    print("  %d actions  ·  %d Inkling-labeled  ·  %d corrections  ·  completion: %s" % (
        info["actions"], info["labeled"], info["corrections"], info["completion"]))
    if info.get("summary"):
        print("  " + info["summary"])
    for warning in info.get("warnings", []):
        print("  Warning: " + warning)
    print("\n  Next: inktrace trace   |   inktrace verify   |   inktrace review")
    return 0


def cmd_trace(args):
    path = _resolve_episode(args)
    trace_path = path / "trace.reviewed.jsonl"
    if not trace_path.exists():
        trace_path = path / "trace.inkling.jsonl"
    if not trace_path.exists():
        raise cap.Problem("No trace yet. Run  inktrace annotate  first.")
    rows = [json.loads(l) for l in trace_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.jsonl:
        for row in rows:
            sys.stdout.write(json.dumps(row, separators=(",", ":")) + "\n")
        return 0
    apps = {((r.get("input") or {}).get("app") or "") for r in rows} - {""}
    multi_app = len(apps) > 1
    print("  %s  (%s)\n" % (path.name, trace_path.name))
    for row in rows:
        t = row["t_ms"] / 1000
        desc = row["action"]
        inp = row.get("input") or {}
        if row["action"] in ("click", "double_click") and inp.get("x_rel") is not None:
            desc += " (%d%%,%d%%)" % (100 * inp["x_rel"], 100 * inp["y_rel"])
        elif row["action"] == "drag" and inp.get("x_rel") is not None and inp.get("x2_rel") is not None:
            desc += " (%d%%,%d%%)→(%d%%,%d%%)" % (
                100 * inp["x_rel"], 100 * inp["y_rel"], 100 * inp["x2_rel"], 100 * inp["y2_rel"])
        elif row["action"] == "type":
            desc += " %d chars" % len(inp.get("text", ""))
        elif row["action"] == "keypress":
            mods = "+".join(inp.get("flags") or [])
            k = inp.get("key", "?")
            desc += " " + ((mods + "+" + k) if mods else k)
        target = row.get("target") or "—"
        if multi_app and inp.get("app"):
            target = "[%s] %s" % (inp["app"], target)
        effect = row.get("effect") or ""
        mark = {"high": "·", "low": "?", "mechanical": "!"}.get(row.get("confidence"), " ")
        if row.get("review_state") == "rejected":
            mark = "×"
        elif row.get("review_state") in ("accepted", "edited"):
            mark = "✓"
        line = "  %6.1fs  %-25s %-34s %s" % (t, desc, target[:34], effect[:46])
        if row.get("error_visible"):
            line += "  [error visible]"
        if row.get("correction_of"):
            line += "  [corrects step %d]" % row["correction_of"]
        print("%s %s" % (mark, line))
    print("\n  · high   ? low   ! mechanical   ✓ reviewed   × rejected")
    return 0


def cmd_review(args):
    from .review import review_episode
    if not sys.stdin.isatty():
        raise cap.Problem("Run review in an interactive terminal.")
    path = _resolve_episode(args)
    try:
        out, counts = review_episode(path, all_steps=args.all)
    except ValueError as exc:
        raise cap.Problem(str(exc))
    if out is None:
        print("  All %d steps are high confidence — nothing flagged. Use --all to review every step." % counts.get("total", 0))
        return 0
    print("  Reviewed trace saved:  %s" % out)
    print("  accepted %d  ·  edited %d  ·  rejected %d" % (
        counts["accepted"], counts["edited"], counts["rejected"]))
    return 0


def cmd_export(args):
    from . import export as ex
    try:
        episodes = ex.resolve_episodes(args.episodes, root=args.root,
                                       all_episodes=args.all, tag=args.tag,
                                       only_reviewed=args.only_reviewed,
                                       only_passed=args.only_passed)
        formats = tuple(f.strip() for f in args.formats.split(",") if f.strip())
        if not set(formats) <= {"grounding", "sft", "dpo"}:
            raise cap.Problem("Formats must be a comma list of: grounding, sft, dpo")
        dest, manifest = ex.export_dataset(
            episodes, args.name, out_root=args.out, formats=formats,
            redact=args.redact_text, eval_fraction=args.eval_fraction)
    except ex.ExportProblem as exc:
        raise cap.Problem(str(exc))
    stats = manifest["stats"]
    print("\n  Dataset exported:  %s" % dest)
    print("  %d episodes (%d train / %d eval)  ·  %d grounding  ·  %d sft  ·  %d dpo pairs" % (
        stats["episodes"], stats["train_episodes"], stats["eval_episodes"],
        stats["grounding"], stats["sft"], stats["dpo"]))
    print("  labels: %d inkling · %d mechanical · %d human-reviewed  ·  skipped %d" % (
        stats["inkling_rows"], stats["mechanical_rows"], stats["human_rows"], stats["skipped_rows"]))
    if args.redact_text:
        print("  typed text redacted to <typed:N> placeholders")
    return 0


def cmd_demo(args):
    """Synthetic episode -> real annotation -> trace. No permissions needed."""
    from .demo import create_demo_episode
    print("  Building synthetic demo episode (generated frames, scripted events)…")
    path = create_demo_episode(root=args.root)
    print("  Episode:  %s" % path)
    if args.skip_annotate:
        print("  Skipping annotation. Run  inktrace annotate \"%s\"  when ready." % path)
        return 0
    try:
        rt = cfg_mod.resolve_runtime(args)
        ol.require_allowed(rt["endpoint"], rt["allow_remote"], rt["provider"])
        model = ol.resolve_model(rt["model"], endpoint=rt["endpoint"]) if rt["provider"] == "ollama" else rt["model"]
        if not model:
            raise cap.Problem("Model required for openai provider (pass --model or run `inktrace config remote`).")
    except ol.OllamaProblem as exc:
        raise cap.Problem(str(exc))
    print("  Annotating (%s · %s)…\n" % (rt["mode"], model))
    try:
        annot.annotate_episode(path, model=model, provider=rt["provider"],
                               endpoint=rt["endpoint"], allow_remote=rt["allow_remote"],
                               api_key=rt["api_key"])
    except ol.OllamaProblem as exc:
        raise cap.Problem(str(exc) + "\n  Episode created fine — annotate later with: inktrace annotate \"%s\"" % path)
    args2 = argparse.Namespace(episode=str(path), root=args.root, jsonl=False)
    return cmd_trace(args2)


def cmd_verify(args):
    from .verify import render_verify
    path = _resolve_episode(args)
    try:
        out, n = render_verify(path)
    except FileNotFoundError:
        raise cap.Problem("No trace yet. Run  inktrace annotate  first.")
    print("  %d pointer overlays written:  %s" % (n, out))
    if not args.no_open:
        import subprocess
        subprocess.run(["open", str(out)], check=False)
    else:
        print("  Open it:  open \"%s\"" % out)
    return 0


def cmd_build(args):
    cap.build_helper(force=True)
    print("  Capture helper built: " + str(cap.HELPER))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="inktrace",
        description="Local-first computer-use trace recorder & dataset builder.")
    sub = parser.add_subparsers(dest="command")

    rec = sub.add_parser("record", help="record a full screen or single window")
    rec.add_argument("title", nargs="?", help="optional task description")
    rec.add_argument("--screen", action="store_true", help="record the entire main display (all apps & Spaces)")
    rec.add_argument("--tag", action="append", help="optional label(s) for export filtering (repeatable or comma-separated)")
    rec.add_argument("--check", help="shell command run on stop to verify task end-state (exit 0 = pass)")
    rec.add_argument("--fps", type=float, default=2.0, help="frames per second (0.5–4, default 2)")
    rec.add_argument("--root", help=argparse.SUPPRESS)
    rec.set_defaults(fn=cmd_record)

    cfg = sub.add_parser("config", help="configure local or remote annotation backend")
    cfg_sub = cfg.add_subparsers(dest="config_action")
    cfg_local = cfg_sub.add_parser("local", help="use an airgapped local model (Ollama, mlx-vlm, LM Studio, local vLLM)")
    cfg_local.add_argument("--model", help="local model name (default: auto-detect for Ollama)")
    cfg_local.add_argument("--endpoint", help="local loopback URL (default: http://127.0.0.1:11434)")
    cfg_local.add_argument("--provider", choices=["ollama", "openai"], help=argparse.SUPPRESS)
    cfg_remote = cfg_sub.add_parser("remote", help="use a remote/ZDR endpoint (e.g. Modal)")
    cfg_remote.add_argument("--endpoint", required=True, help="model server URL")
    cfg_remote.add_argument("--model", required=True, help="model ID on the server")
    cfg_remote.add_argument("--provider", choices=["ollama", "openai"], help="auto-detected if omitted")
    cfg_remote.add_argument("--api-key", help="API key (stored 0600, or use INKTRACE_API_KEY env)")
    cfg_sub.add_parser("reset", help="reset config to local defaults")
    cfg.set_defaults(fn=cmd_config)

    eps = sub.add_parser("episodes", help="list recorded episodes")
    eps.add_argument("--root", help=argparse.SUPPRESS)
    eps.set_defaults(fn=cmd_episodes)

    show = sub.add_parser("show", help="inspect raw capture stats (default: latest)")
    show.add_argument("episode", nargs="?", help="episode directory")
    show.add_argument("--root", help=argparse.SUPPRESS)
    show.add_argument("--jsonl", action="store_true", help="dump capture.jsonl to stdout")
    show.set_defaults(fn=cmd_show)

    ann = sub.add_parser("annotate", help="label an episode (uses saved config; local by default)")
    ann.add_argument("episode", nargs="?", help="episode directory (default: latest)")
    ann.add_argument("--local", action="store_true", help="force local loopback Ollama for this run")
    ann.add_argument("--force", action="store_true", help="re-annotate even if a trace exists")
    ann.add_argument("--root", help=argparse.SUPPRESS)
    ann_ovr = ann.add_argument_group("one-off backend overrides (normally set via `inktrace config`)")
    ann_ovr.add_argument("--model", help="override model")
    ann_ovr.add_argument("--provider", choices=["ollama", "openai"], help="override provider")
    ann_ovr.add_argument("--endpoint", help="override model server URL")
    ann_ovr.add_argument("--allow-remote", action="store_true",
                         help="permit one-off non-loopback --endpoint")
    ann.set_defaults(fn=cmd_annotate)

    tr = sub.add_parser("trace", help="print the annotated timeline")
    tr.add_argument("episode", nargs="?", help="episode directory (default: latest)")
    tr.add_argument("--root", help=argparse.SUPPRESS)
    tr.add_argument("--jsonl", action="store_true", help="dump trace rows to stdout")
    tr.set_defaults(fn=cmd_trace)

    rev = sub.add_parser("review", help="fast terminal review of flagged steps")
    rev.add_argument("episode", nargs="?", help="episode directory (default: latest)")
    rev.add_argument("--root", help=argparse.SUPPRESS)
    rev.add_argument("--all", action="store_true", help="review every step, not just flagged ones")
    rev.set_defaults(fn=cmd_review)

    ex = sub.add_parser("export", help="export validated episodes into a portable dataset")
    ex.add_argument("episodes", nargs="*", help="episode directories (default: latest)")
    ex.add_argument("-n", "--name", required=True, help="dataset name (alphanumeric, - or _)")
    ex.add_argument("--all", action="store_true", help="export all annotated episodes")
    ex.add_argument("--tag", action="append", help="filter by label(s) (repeatable or comma-separated, AND)")
    ex.add_argument("--only-reviewed", action="store_true", help="only include human-reviewed episodes")
    ex.add_argument("--only-passed", action="store_true", help="only include episodes whose --check passed")
    ex.add_argument("--formats", default="grounding,sft,dpo", help="comma list: grounding,sft,dpo")
    ex.add_argument("--redact-text", action="store_true",
                    help="replace exact typed text with <typed:N> placeholders")
    ex.add_argument("--eval-fraction", type=float, default=0.1,
                    help="fraction of episodes assigned to eval split (deterministic)")
    ex.add_argument("--out", help="dataset root (default ~/.inktrace/datasets)")
    ex.add_argument("--root", help=argparse.SUPPRESS)
    ex.set_defaults(fn=cmd_export)

    demo = sub.add_parser("demo", help="synthetic episode through the real pipeline — no permissions needed")
    demo.add_argument("--skip-annotate", action="store_true", help="only build the episode")
    demo.add_argument("--local", action="store_true", help="force local loopback Ollama for this run")
    demo.add_argument("--root", help=argparse.SUPPRESS)
    demo_ovr = demo.add_argument_group("one-off backend overrides")
    demo_ovr.add_argument("--model", help="override model")
    demo_ovr.add_argument("--provider", choices=["ollama", "openai"], help="override provider")
    demo_ovr.add_argument("--endpoint", help="override model server URL")
    demo_ovr.add_argument("--allow-remote", action="store_true",
                          help="permit one-off non-loopback --endpoint")
    demo.set_defaults(fn=cmd_demo)

    ver = sub.add_parser("verify", help="visual grounding check: crosshairs, AX boxes & drags in browser")
    ver.add_argument("episode", nargs="?", help="episode directory (default: latest)")
    ver.add_argument("--no-open", action="store_true", help="write verify.html without launching the browser")
    ver.add_argument("--open", action="store_true", help=argparse.SUPPRESS)
    ver.add_argument("--root", help=argparse.SUPPRESS)
    ver.set_defaults(fn=cmd_verify)

    build = sub.add_parser("build", help="rebuild the Swift capture helper")
    build.set_defaults(fn=cmd_build)

    args = parser.parse_args(argv)
    if not hasattr(args, "fn"):
        parser.print_help()
        return 0
    try:
        return args.fn(args)
    except KeyboardInterrupt:
        log("\n  Cancelled.")
        return 130
    except cap.Problem as exc:
        log("\n  " + str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
