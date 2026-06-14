"""vLLM client — the only networked component.

Talks to a local vLLM server (OpenAI-compatible) running on the AMD GPU.
Isolated here so engine.py and the tests stay pure/offline-testable.
"""
import json
import os
import requests

from .engine import SYSTEM_PROMPT, FEWSHOT, GUIDED_JSON, assemble

VLLM_URL = os.environ.get("VLLM_URL", "http://localhost:8000/v1/chat/completions")
MODEL = os.environ.get("VLLM_MODEL", "Qwen/Qwen2-7B-Instruct")


def classify(text, timeout=60):
    """Call the model; return parsed JSON dict. Raises on transport/parse error."""
    body = {
        "model": MODEL,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, *FEWSHOT,
                     {"role": "user", "content": text}],
        "temperature": 0,
        "max_tokens": 600,
        "guided_json": GUIDED_JSON,  # ignored gracefully by builds without it
    }
    r = requests.post(VLLM_URL, json=body, timeout=timeout)
    raw = r.json()["choices"][0]["message"]["content"]
    raw = raw.replace("```json", "").replace("```", "").strip()
    return json.loads(raw)


def route(text):
    """Full pipeline against the live model. Falls back to human review on failure."""
    try:
        c = classify(text)
    except Exception as e:
        return assemble(text, "General Inquiry & Access", [], extra={
            "category": "unparsed", "sentiment": "calm",
            "summary": "Model output could not be parsed.",
            "rationale": f"Flagged for human review ({e}).",
            "confidence": 0.0, "review": True,
        })
    return assemble(text, c.get("team", "General Inquiry & Access"), c.get("signals", []), extra={
        "category": c.get("category", ""), "sentiment": c.get("sentiment", ""),
        "summary": c.get("summary", ""), "rationale": c.get("rationale", ""),
    })
