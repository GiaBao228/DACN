# utils.py
import json
from pathlib import Path

def stream_jsonl(path, max_lines=None):
    """Yield parsed JSON dict per line (streaming)."""
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_lines and i >= max_lines:
                break
            yield json.loads(line)

def safe_get(o, *keys, default=None):
    for k in keys:
        if o is None:
            return default
        o = o.get(k) if isinstance(o, dict) else None
    return o if o is not None else default
