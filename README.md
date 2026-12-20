# InkTrace

Local-first macOS CLI for recording desktop sessions as structured, frame-paired action traces and exporting them to structured traces.

Use it to capture real GUI workflows (single window or full display), align raw clicks/keystrokes/scrolls into step-by-step actions with before/after screenshots, optionally annotate steps with a local or remote VLM, visually verify coordinates, and export validated datasets for agent evaluation, GUI grounding, SFT, or preference/recovery (DPO) training.

**How it works:** A native Swift helper (`ScreenCaptureKit` + `CGEventTap` + Accessibility APIs) records frames, inputs, active app names, and element bounding boxes on a single clock into `~/.inktrace/`. Raw captures stay local. Python CLI handles all trace structuring including alignment, VLM annotation, human review/visual verification, and JSONL export.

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
# Record full display (cross-app, Spaces) or pick a single window interactively
inktrace record --screen "update DNS record" --tag browser,eval
inktrace record "export quarterly report" --check "test -s ~/Desktop/report.csv"
# Stop from any app with Ctrl+Opt+Cmd+S, or Return in the terminal (Ctrl+C discards)

# Annotate, inspect, visually verify coordinates/bboxes, review flagged steps, export
inktrace annotate
inktrace trace
inktrace verify
inktrace review
inktrace export -n cu-dataset --all
inktrace export -n cu-eval --tag eval --only-reviewed --only-passed
```

Run `inktrace demo` to exercise the pipeline on a synthetic episode without macOS permissions (`inktrace demo --skip-annotate` skips VLM labeling).

## Annotation backends

Capture is always local. Annotation defaults to loopback-only (`127.0.0.1` / `localhost`) and refuses non-loopback endpoints unless explicitly opted in via `inktrace config remote` or `--allow-remote`.

Raw typed text and Accessibility titles are omitted from VLM text prompts—only downscaled frames (768px max edge) and mechanical action descriptions are sent. Note that anything visibly rendered on screen in the captured frames is still visible to the VLM.

```sh
# Local (loopback only): Ollama (default)
inktrace config local
inktrace config local --model qwen2.5vl:7b

# Local: OpenAI-compatible server (mlx-vlm, LM Studio, local vLLM / SGLang)
inktrace config local \
  --endpoint http://127.0.0.1:8080 \
  --model mlx-community/Qwen2.5-VL-7B-Instruct-4bit

# Remote (opt-in): any OpenAI-compatible API or self-hosted VLM server
export INKTRACE_API_KEY="..."
inktrace config remote \
  --endpoint https://api.openai.com \
  --model gpt-4o

inktrace config
inktrace config reset
```

Use `inktrace annotate --local` to force local loopback Ollama for a single run. `OPENAI_API_KEY` is only used automatically for `*.openai.com` hosts; other remote endpoints read `INKTRACE_API_KEY` or the key saved via `--api-key`.

## Output layout

All data is stored under `~/.inktrace/` (`0700` dirs, `0600` files).

```text
~/.inktrace/episodes/<stamp>-<slug>/
  meta.json              bounds, tags, optional --check result, capture stats
  capture.jsonl          timestamped frames + raw events (app + AX role/bbox)
  frames/NNNNNN.jpg      captured JPEGs (up to 1600px max edge)
  trace.inkling.jsonl    aligned actions + VLM labels + label_source provenance
  trace.reviewed.jsonl   human-reviewed trace (preferred by trace, verify, export)
  annotation.json        model, summary, completion, correction count
  verify.html            click crosshairs, AX boxes, and drag vectors over frames

~/.inktrace/datasets/<name>/
  manifest.json          episodes, deterministic train/eval splits, tags, check stats
  images/                copied referenced frames (raw episode frames stay immutable)
  grounding.jsonl        (image, target) -> (x, y) + optional AX bbox and ax_role
  sft.jsonl              (instruction, history, image) -> action + post_image, intent, effect, evidence
  dpo.jsonl              (instruction, history, image) -> chosen vs rejected + error_image
```

Export notes:

- `train`/`eval` splits are hashed from episode names so re-exports are deterministic.
- Steps rejected in `inktrace review` are omitted from exported JSONL.
- `--redact-text` replaces typed strings with `<typed:N>`.
- `--formats` selects any subset of `grounding,sft,dpo`.
- Exports validate fail-closed and stage into a temporary directory before replacing an existing dataset.

## Development

```sh
python3 -m unittest discover -s tests
inktrace build   # rebuild ~/.inktrace/bin/inktrace-capture
```
