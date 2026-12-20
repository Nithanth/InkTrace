"""Model providers: loopback Ollama by default, explicit remote endpoints opt-in.

Privacy guardrail: anything other than 127.0.0.1/localhost requires the caller to
have passed allow_remote=True, which the CLI only sets via the --allow-remote flag.
"""
import http.client
import json
import os
import random
import time
from urllib.parse import urlparse

HOST, PORT = "127.0.0.1", 11434
MODEL = "inkling-2-mini"
DEFAULT_ENDPOINT = "http://%s:%d" % (HOST, PORT)
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}


class OllamaProblem(Exception):
    pass


def parse_endpoint(endpoint):
    """Normalize an endpoint URL -> (host, port, use_tls). Raises on junk."""
    endpoint = (endpoint or DEFAULT_ENDPOINT).rstrip("/")
    if "://" not in endpoint:
        endpoint = "http://" + endpoint
    parsed = urlparse(endpoint)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise OllamaProblem("Bad endpoint %r — use http(s)://host:port" % endpoint)
    port = parsed.port or (443 if parsed.scheme == "https" else 11434)
    return parsed.hostname, port, parsed.scheme == "https"


def require_allowed(endpoint, allow_remote, provider="ollama"):
    host, _, _ = parse_endpoint(endpoint)
    if host in LOOPBACK_HOSTS:
        return
    if not allow_remote:
        raise OllamaProblem(
            "Endpoint %r is not loopback. Frame images and action descriptions would leave this "
            "machine. If this is your own VM or a provider you trust, re-run with --allow-remote." % host)


def is_openai_host(host):
    return host == "api.openai.com" or host.endswith(".openai.com")


def _connect(host, port, use_tls, timeout):
    cls = http.client.HTTPSConnection if use_tls else http.client.HTTPConnection
    return cls(host, port, timeout=timeout)


def _post(path, body, timeout, endpoint=None):
    host, port, use_tls = parse_endpoint(endpoint)
    client = _connect(host, port, use_tls, timeout)
    try:
        client.request("POST", path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        reply = client.getresponse()
        raw = reply.read(8 * 1024 * 1024 + 1)
        if len(raw) > 8 * 1024 * 1024:
            raise OllamaProblem("Response too large.")
        if reply.status != 200:
            detail = ""
            try:
                err = json.loads(raw).get("error", "")
                detail = (json.dumps(err) if isinstance(err, dict) else str(err))[:200]
            except (ValueError, AttributeError, TypeError):
                pass
            raise OllamaProblem("HTTP %d for %s. %s" % (reply.status, path, detail))
        return json.loads(raw)
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise OllamaProblem("Cannot reach model server at %s:%d." % (host, port)) from exc
    finally:
        client.close()


# ---------- ollama provider ----------

def installed_models(endpoint=None):
    host, port, use_tls = parse_endpoint(endpoint)
    client = _connect(host, port, use_tls, 10)
    try:
        client.request("GET", "/api/tags")
        reply = client.getresponse()
        if reply.status != 200:
            return []
        return [m.get("name", "") for m in json.loads(reply.read()).get("models", [])]
    except (OSError, http.client.HTTPException, ValueError):
        return []
    finally:
        client.close()


def _match_model(want, installed):
    for name in installed:
        if name == want:
            return name
    if ":" not in want:
        for name in installed:
            if name.startswith(want + ":"):
                return name
    return None


def resolve_model(preferred=None, endpoint=None):
    installed = installed_models(endpoint)
    if not installed:
        raise OllamaProblem(
            "No models found (or server unreachable). Try:  ollama pull qwen2.5vl:7b")
    if preferred:
        return _match_model(preferred, installed) or preferred
    for want in (MODEL, "qwen2.5vl:7b", "qwen2.5vl:3b", "gemma3:4b"):
        match = _match_model(want, installed)
        if match:
            return match
    return installed[0]


def check_local_model(model=MODEL, endpoint=None):
    try:
        info = _post("/api/show", {"model": model}, timeout=15, endpoint=endpoint)
    except OllamaProblem as exc:
        raise OllamaProblem(
            "Model %r not available. Install once with:  ollama pull %s" % (model, model)) from exc
    if info.get("remote_model") or info.get("remote_host"):
        raise OllamaProblem("Model %r is cloud-backed on this server. Use a fully local copy." % model)
    caps = info.get("capabilities")
    if caps and "vision" not in caps:
        raise OllamaProblem("Model %r does not report vision support." % model)
    return True


def ollama_chat(model, messages, schema=None, timeout=240, max_predict=8192, num_ctx=16384, endpoint=None):
    body = {"model": model, "stream": False, "messages": messages,
            "think": False,
            "options": {"temperature": 0, "num_predict": max_predict, "num_ctx": num_ctx}}
    if schema:
        body["format"] = schema
    reply = _post("/api/chat", body, timeout=timeout, endpoint=endpoint)
    return reply.get("message", {}).get("content", "")


# ---------- openai-compatible provider ----------

def chat_path(endpoint):
    """Build the OpenAI-compatible chat completions path while preserving base paths."""
    endpoint = (endpoint or "https://api.openai.com").rstrip("/")
    if "://" not in endpoint:
        endpoint = "http://" + endpoint
    path = urlparse(endpoint).path.rstrip("/")
    if path.endswith("/chat/completions"):
        return path
    if path.endswith(("/v1", "/openai")):
        return path + "/chat/completions"
    return (path + "/v1/chat/completions") if path else "/v1/chat/completions"


def openai_chat(model, messages, schema=None, timeout=240, endpoint=None, api_key=None):
    """OpenAI-compatible chat completions — works for Modal, vLLM, OpenRouter, MLX, LM Studio, OpenAI."""
    endpoint = endpoint or "https://api.openai.com"
    host, port, use_tls = parse_endpoint(endpoint)
    env_key = os.environ.get("INKTRACE_API_KEY") or (os.environ.get("OPENAI_API_KEY") if is_openai_host(host) else None)
    api_key = api_key or env_key
    if not api_key and host not in LOOPBACK_HOSTS:
        hint = "INKTRACE_API_KEY or OPENAI_API_KEY" if is_openai_host(host) else "INKTRACE_API_KEY (or --api-key via `inktrace config remote`)"
        raise OllamaProblem("Set %s for the openai provider." % hint)
    converted = []
    for msg in messages:
        if msg.get("images"):
            parts = [{"type": "text", "text": msg["content"]}]
            for img in msg["images"]:
                parts.append({"type": "image_url",
                              "image_url": {"url": "data:image/jpeg;base64," + img}})
            converted.append({"role": msg["role"], "content": parts})
        else:
            converted.append({"role": msg["role"], "content": msg["content"]})
    body = {"model": model, "messages": converted, "temperature": 0, "max_tokens": 8192}
    if schema:
        body["response_format"] = {"type": "json_schema",
                                   "json_schema": {"name": "inktrace", "schema": schema, "strict": True}}
    req_path = chat_path(endpoint)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    last_detail = ""
    for attempt in range(5):
        client = _connect(host, port, use_tls, timeout)
        try:
            client.request("POST", req_path, json.dumps(body).encode(), headers)
            reply = client.getresponse()
            raw = reply.read(8 * 1024 * 1024 + 1)
            if len(raw) > 8 * 1024 * 1024:
                raise OllamaProblem("Response too large.")
            if reply.status in (429, 502, 503, 504) and attempt < 4:
                last_detail = "HTTP %d" % reply.status
                time.sleep(min(5 * (2 ** attempt), 45) + random.uniform(0, 2))
                continue
            if reply.status != 200:
                detail = raw[:200].decode("utf-8", "replace")
                raise OllamaProblem("HTTP %d from openai provider. %s" % (reply.status, detail))
            data = json.loads(raw)
            content = data["choices"][0]["message"].get("content")
            return content if isinstance(content, str) else ""
        except (OSError, http.client.HTTPException, KeyError, IndexError, ValueError, TypeError) as exc:
            raise OllamaProblem("openai-compatible request failed: %s" % exc) from exc
        finally:
            client.close()
    raise OllamaProblem("openai provider unavailable after retries (%s)." % (last_detail or "rate-limited"))


def chat(model, messages, schema=None, timeout=240, provider="ollama", endpoint=None, api_key=None):
    if provider == "openai":
        return openai_chat(model, messages, schema=schema, timeout=timeout, endpoint=endpoint, api_key=api_key)
    return ollama_chat(model, messages, schema=schema, timeout=timeout, endpoint=endpoint)
