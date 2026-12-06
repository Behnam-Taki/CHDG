"""Shared loader for the CHDG-Text corpora (texts.jsonl as written by generation.py or re-wrapped as a JSON list)."""
import json
from pathlib import Path


def load_texts(path):
    """Return a list of dicts with at least key, node_id, text. Accepts JSON lines, a JSON array, or the
    '[{...}\\n,{...}\\n...]' layout seen in some exports."""
    raw = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
        rows = data if isinstance(data, list) else [data]
    except json.JSONDecodeError:
        rows = []
        for line in raw.splitlines():
            line = line.strip().lstrip("[").lstrip(",").rstrip("]").strip()
            if line:
                rows.append(json.loads(line))
    rows = [r for r in rows if isinstance(r.get("text"), str) and r["text"].strip()]
    keys = [r["key"] for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{path}: duplicate document keys")
    return rows


def parent(node_id):
    return node_id.rsplit(".", 1)[0]


def leaves_and_siblings(rows):
    """Leaves sorted by id, and sibling pairs (two leaves sharing a parent)."""
    leaves = sorted({r["node_id"] for r in rows})
    by_parent = {}
    for leaf in leaves:
        by_parent.setdefault(parent(leaf), []).append(leaf)
    pairs = [tuple(v) for v in by_parent.values() if len(v) == 2]
    return leaves, sorted(pairs)


def parse_corpus_args(items):
    """['default42=path', ...] -> {'default42': Path}"""
    out = {}
    for item in items:
        name, _, path = item.partition("=")
        if not path:
            raise SystemExit(f"Expected NAME=PATH, got {item!r}")
        out[name] = Path(path)
    return out
