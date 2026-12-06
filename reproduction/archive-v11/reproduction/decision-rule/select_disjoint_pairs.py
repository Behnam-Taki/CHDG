"""Freeze a leaf-disjoint subset using only the archived SciHTC sibling-pair design."""
import argparse
from pathlib import Path
import pandas as pd

def select_pairs(design):
    siblings = design.loc[design["level"].eq(1), ["pair_id", "class_a", "class_b"]].copy()
    if len(siblings) != 97 or siblings["pair_id"].duplicated().any():
        raise ValueError("Expected the 97 archived SciHTC sibling tasks.")
    siblings["lower_id"] = siblings[["class_a", "class_b"]].min(axis=1).astype(int)
    siblings["higher_id"] = siblings[["class_a", "class_b"]].max(axis=1).astype(int)
    if siblings.duplicated(["lower_id", "higher_id"]).any():
        raise ValueError("Duplicated unordered sibling task.")
    selected = []
    used = set()
    for pair in siblings.sort_values(["lower_id", "higher_id"]).itertuples(index=False):
        if pair.lower_id not in used and pair.higher_id not in used:
            selected.append(pair)
            used.update([pair.lower_id, pair.higher_id])
    return pd.DataFrame.from_records(selected, columns=siblings.columns)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = select_pairs(pd.read_csv(args.design))
    rows.to_csv(args.output, index=False)
    print(len(rows), "disjoint pairs")
