"""Excel export: texts, nodes, leaf distances, LCA depths, validation, meta."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

from framework import Tree
from parameters import ParameterSpace
from validation import ValidationReport

_MAX_CELL = 32000


def _clean(x):
    if isinstance(x, str):
        return ILLEGAL_CHARACTERS_RE.sub("", x)[:_MAX_CELL]
    return x


def build_texts_frame(tree: Tree, records: dict[str, dict], extra_columns: bool) -> pd.DataFrame:
    order = {l.node_id: i for i, l in enumerate(tree.leaves())}
    recs = sorted(records.values(), key=lambda r: (order.get(r["node_id"], 10**9), r["sample_index"]))
    rows = []
    for r in recs:
        row = {"text": r["text"], "node_id": r["node_id"], "prompt": r["prompt"]}
        if extra_columns:
            row.update({
                "sample_index": r["sample_index"], "seed_words": r.get("seed_words", ""),
                "persona": r.get("persona", ""), "model": r.get("model", ""), "provider": r.get("provider", ""),
                "generated_at": r.get("generated_at", ""),
            })
        rows.append(row)
    cols = ["text", "node_id", "prompt"] + (
        ["sample_index", "seed_words", "persona", "model", "provider", "generated_at"] if extra_columns else [])
    return pd.DataFrame(rows, columns=cols)


def build_nodes_frame(tree: Tree, space: ParameterSpace) -> pd.DataFrame:
    rows = []
    for n in tree.nodes.values():
        sib = tree.siblings_of(n)
        min_sib = min((n.distribution.distance_to(s.distribution) for s in sib), default=None)
        row = {
            "node_id": n.node_id, "parent_id": n.parent_id, "level": n.level, "is_leaf": n.is_leaf,
            "child_index": n.child_index, "scale": n.scale, "distance_to_parent": n.distance_to_parent,
            "min_distance_to_siblings": min_sib, "derive_attempts": n.attempts,
            "children_ids": ", ".join(n.children_ids),
        }
        row.update(space.flatten(n.distribution.values))
        rows.append(row)
    return pd.DataFrame(rows)


def build_validation_frame(rep: ValidationReport) -> pd.DataFrame:
    rows = [{"section": "check", "name": c["check"], "value": "PASS" if c["passed"] else "FAIL", "detail": c["detail"]}
            for c in rep.checks]
    rows.append({"section": "info", "name": "worst_case_lca_guarantee", "value": str(rep.worst_case_guarantee),
                 "detail": "True only if delta_l > 4 * R_{l+1} holds for every level (conservative bound)"})
    for m in rep.worst_case_margins:
        rows.append({"section": "worst_case_margin", "name": f"level {m['level']}",
                     "value": round(m["margin"], 6), "detail": f"delta={m['delta']:.5f}, 4R={m['4R']:.5f}"})
    for s in rep.level_stats:
        rows.append({"section": "leaf_pair_distance_by_lca_level", "name": f"lca_level {s['lca_level']}",
                     "value": round(s["mean"], 5),
                     "detail": f"pairs={s['n_pairs']}, min={s['min']:.5f}, max={s['max']:.5f}"})
    for v in rep.level_pair_violations:
        rows.append({"section": "lca_order_violations",
                     "name": f"lca {v['shallower_lca_level']} vs {v['deeper_lca_level']}",
                     "value": round(v["rate"], 5), "detail": f"{v['violations']} of {v['comparisons']} comparisons"})
    return pd.DataFrame(rows)


def _format(writer: pd.ExcelWriter, wrap_columns: dict[str, list[str]]) -> None:
    for name, ws in writer.sheets.items():
        ws.freeze_panes = "A2"
        for cell in ws[1]:
            cell.font = Font(name="Arial", bold=True)
        for idx, col in enumerate(ws.columns, 1):
            header = str(col[0].value) if col[0].value is not None else ""
            lengths = [len(str(c.value)) for c in col[1:200] if c.value is not None]
            width = min(60, max([len(header)] + lengths) + 2) if lengths or header else 10
            if header in wrap_columns.get(name, []):
                width = 80
            ws.column_dimensions[get_column_letter(idx)].width = max(width, 8)
        for header_cell in ws[1]:
            if header_cell.value in wrap_columns.get(name, []):
                for c in ws[get_column_letter(header_cell.column)][1:]:
                    c.alignment = Alignment(wrap_text=True, vertical="top")


def export_excel(path: Path, *, tree: Tree, space: ParameterSpace, records: dict[str, dict],
                 report: ValidationReport, meta: dict, extra_text_columns: bool,
                 include_validation: bool) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    texts = build_texts_frame(tree, records, extra_text_columns)
    nodes = build_nodes_frame(tree, space)
    ids = report.leaf_ids
    dist = pd.DataFrame(report.distance_matrix, index=ids, columns=ids).rename_axis("leaf_id").reset_index()
    lca = pd.DataFrame(report.lca_matrix, index=ids, columns=ids).rename_axis("leaf_id").reset_index()
    meta_df = pd.DataFrame([{"key": k, "value": v if isinstance(v, (int, float, bool)) else
                             (v if isinstance(v, str) else json.dumps(v, default=str))}
                            for k, v in meta.items()])
    sheets = {"texts": texts, "nodes": nodes, "leaf_distances": dist, "leaf_lca_level": lca}
    if include_validation:
        sheets["validation"] = build_validation_frame(report)
    sheets["meta"] = meta_df
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.map(_clean).to_excel(writer, sheet_name=name, index=False)
        _format(writer, {"texts": ["text"]})


def export_meta(tree_doc: dict, settings_snapshot: dict, n_texts: int, n_expected: int) -> dict:
    meta = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "tree_id": tree_doc["tree_id"],
        "tree_created_at": tree_doc["created_at"],
        "parameters_sha256": tree_doc["parameters_sha256"],
        "texts_exported": n_texts,
        "texts_expected": n_expected,
    }
    for k, v in (tree_doc.get("meta") or {}).items():
        if k != "validation":
            meta[f"tree_build.{k}"] = v
    for k, v in settings_snapshot.items():
        meta[f"setting.{k}"] = v
    return meta
