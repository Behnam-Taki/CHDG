"""Audit every source trial and draw the four synthetic-document classification profiles."""
import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
PANELS = [
    ("amazon", "Amazon Reviews", "#176982", "(a)"),
    ("dbpedia", "DBpedia", "#8A456F", "(b)"),
    ("wos", "Web of Science", "#B45B22", "(c)"),
    ("scihtc", "SciHTC", "#547448", "(d)"),
]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify(inputs):
    protocol = json.loads((inputs / "protocol.json").read_text())
    selection = read_csv(inputs / "pair_selection.csv")
    seeds = protocol["tree_seeds"]
    assert seeds == [91401,91402,91403]
    profiles, tree_profiles, audits = [], [], []
    collections_total = tasks_total = 0
    for corpus, _, _, _ in PANELS:
        chosen = [r for r in selection if r["corpus"] == corpus]
        levels = sorted({int(r["lca_level"]) for r in chosen})
        assert levels == list(range(levels[-1]+1))
        plan = {(int(r["lca_level"]),int(r["class_a"]),int(r["class_b"])) for r in chosen}
        assert len(chosen) == len(plan) == len(levels)*8
        correct_totals = {h:{} for h in levels}
        for seed in seeds:
            audit = json.loads((inputs/"runs"/f"audit_{corpus}_{seed}.json").read_text())
            assert audit["corpus"] == corpus and audit["seed"] == seed
            assert audit["exact_native_feature_and_score_check"]
            audits.append(audit)
            pairs = read_csv(inputs/"runs"/f"pairs_{corpus}_{seed}.csv")
            coll = read_csv(inputs/"runs"/f"collections_{corpus}_{seed}.csv")
            assert len(coll) == audit["n_collections"] and all(int(c["n_docs"]) == 100 for c in coll)
            assert len({r["sha256"] for r in coll}) == len(coll)
            assert len({r["collection_seed"] for r in coll}) == len(coll)
            assert len(pairs) == audit["n_tasks"] == len(plan)
            observed = {(int(r["lca_level"]),int(r["class_a"]),int(r["class_b"])) for r in pairs}
            assert plan == observed
            assert sum(int(r["validated_against_original"]) for r in pairs) == 1
            for row in pairs:
                h = int(row["lca_level"])
                a,b = int(row["class_a"]),int(row["class_b"])
                assert (h == 0) == (a == b) and 0 <= a <= b
                c, n = int(row["correct"]),int(row["test_n"])
                assert n == 40 and 0 <= c <= n and float(row["accuracy"]) == c/n
                assert int(row["label0_correct"]) + int(row["label1_correct"]) == c
            for h in levels:
                selected = [r for r in pairs if int(r["lca_level"]) == h]
                assert len(selected) == 8
                correct = sum(int(r["correct"]) for r in selected)
                collisions = sum(int(r["train_test_distinct_text_collisions"]) for r in selected)
                correct_totals[h][seed] = correct
                tree_profiles.append(dict(corpus=corpus,tree_seed=seed,lca_level=h,n_tasks=8,
                                          n_test_decisions=320,correct_decisions=correct,
                                          mean_held_out_accuracy=correct/320,train_test_collisions=collisions))
            collections_total += len(coll)
            tasks_total += len(pairs)
        for h in levels:
            c = correct_totals[h]
            eligible = {int(r["n_eligible"]) for r in chosen if int(r["lca_level"]) == h}
            assert len(eligible) == 1
            profiles.append(dict(corpus=corpus,lca_level=h,eligible_pairs_per_tree=eligible.pop(),
                                 evaluated_pairs_per_tree=8,tree_realisations=3,test_documents_per_task=40,
                                 correct_91401=c[91401],correct_91402=c[91402],correct_91403=c[91403],
                                 test_decisions_across_trees=960,
                                 mean_held_out_accuracy=float(mean(Fraction(y,320) for y in c.values()))))
    assert all(len({r["profile_root_sha256"] for r in audits if r["seed"]==s})==1 for s in seeds)
    assert tasks_total == 384
    return profiles, tree_profiles, dict(tree_task_count=tasks_total,document_count=100*collections_total,
               total_test_decisions=40*tasks_total,
               sum_train_test_collision_counts=sum(r["train_test_collisions"] for r in tree_profiles),
               n_topology_seed_profiles=12,tree_runs_with_warnings=[r for r in audits if r["warnings"]])


def draw(rows, output):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.8,"axes.labelsize":9.2,
                         "axes.labelcolor":"#24363e","xtick.color":"#24363e","ytick.color":"#24363e",
                         "axes.edgecolor":"#61727b","axes.axisbelow":True,"pdf.fonttype":42,
                         "ps.fonttype":42,"savefig.facecolor":"white"})
    fig, panels = plt.subplots(2,2,figsize=(7.1,4.55),layout="constrained",sharey=True)
    for ax,(corpus,label,colour,letter) in zip(panels.ravel(),PANELS):
        data = sorted((r for r in rows if r["corpus"] == corpus),key=lambda r:r["lca_level"])
        x = [r["lca_level"] for r in data]
        y = [r["mean_held_out_accuracy"] for r in data]
        ax.axhline(.5,ls=(0,(3,2)),lw=1,color="#89939a",zorder=1)
        ax.plot(x, y, color=colour, lw=1.8, marker="o",ms=4.6,
                markeredgecolor=colour, markerfacecolor="white",markeredgewidth=1.4,zorder=2)
        ax.set(xlabel="LCA level",xlim=(-.10, max(x)+.10),xticks=x,ylim=(.40,1.025),
               yticks=[.4,.5,.6,.7,.8,.9,1.0])
        ax.set_title(letter+"  "+label,loc="left",fontweight="semibold",fontsize=10.2,pad=4.5)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(length=3.1,width=.7,pad=2.8)
        ax.grid(axis="y",lw=.55,color="#dde4e6")
    for ax in panels[:,0]:
        ax.set_ylabel("Mean held-out accuracy")
    for extension in (".pdf", ".png"):
        fig.savefig(output/("exp2_taxonomies"+extension),dpi=300,bbox_inches="tight",pad_inches=.045)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,default=HERE)
    parser.add_argument("--output",type=Path,default=HERE)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    rows,trees,audit = verify(args.inputs)
    write_csv(args.output/"exp2_taxonomies.csv",rows)
    write_csv(args.output/"exp2_taxonomies_by_tree.csv",trees)
    (args.output/"audit_summary.json").write_text(json.dumps(audit,indent=2)+"\n")
    draw(rows,args.output)
    for corpus,*_ in PANELS:
        print(corpus,[r["mean_held_out_accuracy"] for r in rows if r["corpus"]==corpus])
    print(json.dumps(audit,indent=2))


if __name__ == "__main__":
    main()
