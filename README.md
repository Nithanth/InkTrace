# InkTrace

macOS CLI for recording computer-use demonstrations and exporting grounding, SFT, and error-recovery (DPO) datasets.

A native Swift helper (`capture/Capture.swift`) captures display or window frames (`ScreenCaptureKit`), mouse/keyboard events (`CGEventTap`), active app names, and point-of-click Accessibility roles and bounding boxes on one monotonic clock. Raw captures stay local and immutable; Python aligns events into actions (`click`, `double_click`, `drag`, `type`, `keypress`, `scroll`), pairs before/after frames, runs VLM annotation, and exports validated JSONL datasets.

## Requirements

- macOS 14+, Xcode Command Line Tools (`xcode-select --install`), Python 3.9+ (stdlib only)
- Grant **Screen Recording** and **Accessibility** to your terminal in System Settings > Privacy & Security, then restart the terminal.

## Install

```sh
uv tool install -e .
# or: pip install -e .
```

## Workflow

```sh
# Record full display (cross-app, Spaces) or a single window
inktrace record --screen "fix rejected review code" --tag form,eval
inktrace record "export report" --check "test -s ~/Desktop/report.csv"
# Stop from any app with Ctrl+Opt+Cmd+S, or Return in the terminal (Ctrl+C discards)

# Annotate, visually verify coordinates/bboxes, review flagged steps, export
inktrace annotate
inktrace trace
inktrace verify
inktrace review
inktrace export -n cu-dataset --all
inktrace export -n cu-eval --tag eval --only-reviewed --only-passed
```

Run `inktrace demo` to test the pipeline on a synthetic episode without macOS permissions.

## Annotation backends

Capture is always local. Annotation supports two modes and refuses non-loopback URLs unless explicitly opted in via `config remote` or `--allow-remote`. Typed text and AX titles are never sent in VLM prompts—only downscaled 768px frames and mechanical action stubs.

```sh
# Local (airgapped, 127.0.0.1 only): Ollama (default)
inktrace config local
inktrace config local --model qwen2.5vl:7b

# Local: mlx-vlm, LM Studio, or local vLLM / SGLang
inktrace config local \
  --endpoint http://127.0.0.1:8080 \
  --model mlx-community/Qwen2.5-VL-7B-Instruct-4bit

# Cloud ZDR (opt-in): e.g. Modal inkling-2-small
inktrace config remote \
  --endpoint https://inference.us-west.modal.direct \
  --model <endpoint-host>.us-west.modal.direct \
  --api-key "<api-key>"

inktrace config
inktrace config reset
```

Use `inktrace annotate --local` to force local loopback Ollama for a single run.

## Output layout

All data is stored under `~/.inktrace/` (`0700` dirs, `0600` files).

```text
~/.inktrace/episodes/<stamp>-<slug>/
  meta.json              bounds, tags, optional --check result, capture stats
  capture.jsonl          timestamped frames + raw events (app + AX role/bbox)
  frames/NNNNNN.jpg      full-resolution JPEGs
  trace.inkling.jsonl    aligned actions + VLM labels + label_source provenance
  trace.reviewed.jsonl   human-reviewed trace (preferred by trace, verify, export)
  annotation.json        model, summary, completion, correction count
  verify.html            click crosshairs, AX boxes, and drag vectors over frames

~/.inktrace/datasets/<name>/
  manifest.json          episodes, deterministic train/eval splits, tags, check stats
  images/                hardlinked referenced frames
  grounding.jsonl        (image, target) -> (x, y) + optional AX bbox and ax_role
  sft.jsonl              (instruction, history, image) -> action + post_image, intent, effect, evidence
  dpo.jsonl              (instruction, history, image) -> chosen vs rejected + error_image
```

Export notes:

- `train`/`eval` splits are hashed from episode names so re-exports are deterministic.
- Steps rejected in `inktrace review` are omitted from exported JSONL.
- `--redact-text` replaces typed strings with `<typed:N>`.
- `--formats` selects any subset of `grounding,sft,dpo`.

## Development

```sh
python3 -m unittest discover -s tests
inktrace build   # rebuild ~/.inktrace/bin/inktrace-capture
```
