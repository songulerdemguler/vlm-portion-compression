"""Call to a local model through the Ollama chat endpoint, with the JSON schema as output format."""

from __future__ import annotations

import base64
import json
import os
import time

import requests

from common import cfg


def _url() -> str:
    """Chat endpoint. The OLLAMA_URL environment variable overrides config.yaml."""
    return os.environ.get("OLLAMA_URL") or cfg()["ollama"]["url"]


_VERSION: dict[str, str] = {}


def server_version() -> str:
    """Version reported by the Ollama server."""
    u = _url().rsplit("/api/", 1)[0] + "/api/version"
    if u not in _VERSION:
        try:
            _VERSION[u] = requests.get(u, timeout=5).json().get("version", "")
        except Exception:
            _VERSION[u] = ""
    return _VERSION[u]


def generate(model: str, prompt: str, image_bytes: bytes, schema: dict) -> dict:
    """One call with a single image. Returns the parsed output, latency and token counts."""
    o, g = cfg()["ollama"], cfg()["generation"]
    url = _url()
    body = {
        "model": model,
        "stream": False,
        "format": schema,
        "think": bool(o.get("think", False)),
        "options": {
            "temperature": float(g["temperature"]),
            "num_predict": int(g["max_output_tokens"]),
            "num_ctx": int(o["num_ctx"]),
        },
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [base64.b64encode(image_bytes).decode()],
            }
        ],
    }
    t0 = time.perf_counter()
    r = requests.post(url, json=body, timeout=float(g["local_timeout_s"]))
    if r.status_code == 400 and "think" in r.text:
        body.pop("think")
        r = requests.post(url, json=body, timeout=float(g["local_timeout_s"]))
    r.raise_for_status()
    d = r.json()
    text = (d.get("message") or {}).get("content", "")
    return {
        "parsed": json.loads(text),
        "latency_s": time.perf_counter() - t0 - (d.get("load_duration") or 0) / 1e9,
        "prompt_tokens": d.get("prompt_eval_count"),
        "completion_tokens": d.get("eval_count"),
        "cached_prompt_tokens": 0,
        "provider": "ollama",
        "model": model,
        "ollama_version": server_version(),
        "load_s": (d.get("load_duration") or 0) / 1e9,
        "eval_s": ((d.get("prompt_eval_duration") or 0) + (d.get("eval_duration") or 0)) / 1e9,
    }
