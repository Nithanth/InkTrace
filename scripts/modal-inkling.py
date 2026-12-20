"""Launch inkling-2-mini on a Modal GPU sandbox and print the InkTrace command.

Usage:
    python3 scripts/modal-inkling.py [--gpu L40S] [--model inkling-2-mini] [--timeout 3600]

The first run pulls ~20 GB of weights into a persistent Modal volume
(one-time, cached forever after). The script prints an https endpoint;
use it like:

    ./inktrace annotate --endpoint https://<tunnel>.modal.host --model inkling-2-mini --allow-remote

Keep this script running while you annotate; Ctrl-C terminates the sandbox
and billing stops immediately (per-second billing).
"""

import argparse
import json
import sys
import time
import urllib.request

import modal

APP_NAME = "inktrace-inkling"
VOLUME_NAME = "inkling-weights"

ollama_image = (
    modal.Image.debian_slim()
    # zstd is required by Ollama's install script for tarball extraction
    .apt_install("curl", "ca-certificates", "zstd")
    .run_commands("curl -fsSL https://ollama.com/install.sh | sh")
)


def wait_for_ollama(base_url, model, timeout=900):
    """Poll the tunnel until Ollama answers and the requested model is pulled."""
    deadline = time.time() + timeout
    last_note = ""
    base_name = model.split(":")[0]
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(base_url + "/api/tags", timeout=10) as r:
                tags = json.loads(r.read())
            names = [m.get("name", "") for m in tags.get("models", [])]
            if any(n == model or n.startswith(base_name + ":") for n in names):
                return names
            note = "ollama up, pulling model (%d models so far)" % len(names)
        except Exception:
            note = "waiting for sandbox + ollama"
        if note != last_note:
            print("  .. " + note, flush=True)
            last_note = note
        time.sleep(10)
    raise SystemExit("timed out waiting for ollama; check the Modal dashboard logs")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", default="L40S", help="Modal GPU type (L40S, A10G, A100, ...)")
    p.add_argument("--model", default="inkling-2-mini")
    p.add_argument("--timeout", type=int, default=3600, help="sandbox max lifetime, seconds")
    args = p.parse_args()

    app = modal.App.lookup(APP_NAME, create_if_missing=True)
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

    entrypoint = (
        "OLLAMA_HOST=0.0.0.0 ollama serve & "
        "for i in $(seq 1 30); do curl -sf 127.0.0.1:11434/api/version >/dev/null && break; sleep 1; done; "
        f"ollama pull {args.model}; "
        "wait"
    )

    print(f"creating sandbox: gpu={args.gpu} model={args.model}", flush=True)
    sb = modal.Sandbox.create(
        "sh", "-c", entrypoint,
        app=app,
        image=ollama_image,
        gpu=args.gpu,
        volumes={"/root/.ollama": volume},
        encrypted_ports=[11434],
        timeout=args.timeout,
    )
    print(f"sandbox id: {sb.object_id}", flush=True)

    try:
        tunnel = sb.tunnels()[11434]
        url = tunnel.url.rstrip("/")
        print(f"tunnel: {url}", flush=True)
        names = wait_for_ollama(url, args.model)
        base_name = args.model.split(":")[0]
        print(f"model ready: {[n for n in names if n == args.model or n.startswith(base_name + ':')]}", flush=True)
        print()
        print("annotate with:")
        print(f"  inktrace annotate --endpoint {url} --model {args.model} --allow-remote")
        print()
        print("sandbox is running (per-second billing). Ctrl-C here to terminate it.")
        while True:
            time.sleep(30)
            if sb.poll() is not None:
                print("sandbox exited on its own — check Modal dashboard logs")
                break
    except KeyboardInterrupt:
        print("\nterminating sandbox...")
    finally:
        sb.terminate()
        print("sandbox terminated, billing stopped")


if __name__ == "__main__":
    sys.exit(main())
