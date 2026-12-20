"""Local/remote annotation config stored in ~/.inktrace/config.json (mode 0600).

Default mode is strictly local loopback Ollama. Switching to remote via
`inktrace config remote ...` is an explicit user opt-in stored on disk so
subsequent `inktrace annotate` calls don't need a wall of CLI flags.
"""
import json
import os
from pathlib import Path

from . import ollama as ol
from .episode import mkdir_private

CONFIG_PATH = Path.home() / ".inktrace" / "config.json"

DEFAULTS = {
    "mode": "local",
    "provider": "ollama",
    "endpoint": ol.DEFAULT_ENDPOINT,
    "model": None,
    "api_key": None,
}


def mask_secret(value):
    if not value:
        return None
    if len(value) <= 10:
        return "***"
    return value[:6] + "…" + value[-4:]


def load_config(path=None):
    path = Path(path) if path else CONFIG_PATH
    cfg = dict(DEFAULTS)
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cfg.update({k: raw[k] for k in DEFAULTS if k in raw})
        except (ValueError, OSError):
            pass
    return cfg


def save_config(cfg, path=None):
    path = Path(path) if path else CONFIG_PATH
    mkdir_private(path.parent)
    clean = {k: cfg.get(k, DEFAULTS[k]) for k in DEFAULTS}
    path.write_text(json.dumps(clean, indent=2) + "\n", encoding="utf-8")
    os.chmod(path, 0o600)
    return path


def resolve_runtime(args, config_path=None):
    """Merge CLI flags > env vars > saved config into (mode, provider, endpoint, model, api_key, allow_remote)."""
    cfg = load_config(config_path)
    mode = cfg.get("mode") or "local"

    cli_provider = getattr(args, "provider", None)
    cli_endpoint = getattr(args, "endpoint", None)
    cli_model = getattr(args, "model", None)
    cli_allow_remote = bool(getattr(args, "allow_remote", False))
    cli_local = bool(getattr(args, "local", False))

    if cli_local:
        return {
            "mode": "local",
            "provider": "ollama",
            "endpoint": ol.DEFAULT_ENDPOINT,
            "model": cli_model,
            "api_key": None,
            "allow_remote": False,
        }

    provider = cli_provider or os.environ.get("INKTRACE_PROVIDER") or cfg.get("provider") or "ollama"
    env_endpoint = os.environ.get("INKTRACE_ENDPOINT")
    endpoint = cli_endpoint or env_endpoint or cfg.get("endpoint")
    model = cli_model or os.environ.get("INKTRACE_MODEL") or cfg.get("model")

    # Explicit non-loopback endpoint override (CLI or env) still requires --allow-remote
    # unless it matches the user's saved remote config.
    saved_ep = (cfg.get("endpoint") or "").rstrip("/")
    override_ep = (cli_endpoint or env_endpoint or "").rstrip("/")
    same_endpoint = (not override_ep) or (override_ep == saved_ep)
    if same_endpoint:
        allow_remote = cli_allow_remote or (mode == "remote")
    else:
        allow_remote = cli_allow_remote

    host = ol.parse_endpoint(endpoint)[0]
    effective_mode = "remote" if host not in ol.LOOPBACK_HOSTS else "local"
    env_key = os.environ.get("INKTRACE_API_KEY") or (os.environ.get("OPENAI_API_KEY") if ol.is_openai_host(host) else None)
    saved_key = cfg.get("api_key") if (same_endpoint and effective_mode == "remote") else None
    api_key = env_key or saved_key
    return {
        "mode": effective_mode,
        "provider": provider,
        "endpoint": endpoint,
        "model": model,
        "api_key": api_key,
        "allow_remote": allow_remote,
    }
