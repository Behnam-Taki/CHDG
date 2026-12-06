"""Save / load the tree (tree.json) so tree construction and text generation are separate stages."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from framework import Distribution, Node, Tree
from parameters import ParameterSpace


def compute_tree_id(tree: Tree, space: ParameterSpace) -> str:
    payload = [[nid, space.to_json(n.distribution.values)] for nid, n in tree.nodes.items()]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def save_tree(tree: Tree, space: ParameterSpace, path: Path, meta: dict) -> str:
    tree_id = compute_tree_id(tree, space)
    doc = {
        "format_version": 1,
        "tree_id": tree_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "depth": tree.depth,
        "branching": tree.branching,
        "scales": tree.scales,
        "parameters_sha256": space.source_sha256,
        "meta": meta,
        "nodes": [
            {
                "node_id": n.node_id,
                "parent_id": n.parent_id,
                "level": n.level,
                "child_index": n.child_index,
                "is_leaf": n.is_leaf,
                "scale": n.scale,
                "distance_to_parent": n.distance_to_parent,
                "attempts": n.attempts,
                "children_ids": n.children_ids,
                "theta": space.to_json(n.distribution.values),
            }
            for n in tree.nodes.values()
        ],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    return tree_id


def load_tree(path: Path, space: ParameterSpace,
              dist_from_json: Callable[[dict], Distribution]) -> tuple[Tree, dict]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("parameters_sha256") != space.source_sha256:
        raise ValueError(
            "parameters.json changed since tree.json was built. Rebuild the tree (python main.py tree)."
        )
    nodes: dict[str, Node] = {}
    for r in doc["nodes"]:
        nodes[r["node_id"]] = Node(
            node_id=r["node_id"], parent_id=r["parent_id"], level=r["level"], child_index=r["child_index"],
            scale=r["scale"], distance_to_parent=r["distance_to_parent"], attempts=r["attempts"],
            distribution=dist_from_json(r["theta"]), is_leaf=r["is_leaf"], children_ids=list(r["children_ids"]),
        )
    tree = Tree(doc["depth"], doc["branching"], doc["scales"], nodes)
    if compute_tree_id(tree, space) != doc["tree_id"]:
        raise ValueError("tree.json is corrupted (tree_id mismatch).")
    return tree, doc
