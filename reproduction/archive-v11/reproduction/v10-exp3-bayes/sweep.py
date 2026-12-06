"""Full-observation Bayes accuracy on matched symbolic tree blocks in Experiment 3."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time

for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
DRAWS = 64
SEEDS = tuple(range(91001, 91025))
CONFIGS = (106,10,65,9031,9032)
BASE_SEED = 102109

def diagnostic_table(rows, **kwargs):
    """Stable textual representation used in the archived model-description hashes."""
    header = kwargs.get("headers")
    entries = ([header] if header else []) + list(rows)
    return "\n".join(" ".join(map(str, row)) for row in entries)


def use_modules(reproduction):
    code = reproduction / "outputs/r16_exp3/rerun/code"
    law_path = reproduction / "v7-document-kl/run.py"
    sys.path.insert(0, str(code))
    from compare_trees import get_tree
    from distribution import general
    general.tabulate = diagnostic_table
    from pilot_repair import AUDIT, install
    spec = importlib.util.spec_from_file_location("document_law", law_path)
    law = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = law
    spec.loader.exec_module(law)
    install()
    AUDIT.clear()
    return get_tree, law, AUDIT

def compute(task):
    reproduction, out, seed, config = task
    dest = out / f"s{seed}_c{config}.npz"
    if dest.exists():
        return dest.name
    start = time.monotonic()
    get_tree, law, audit = use_modules(reproduction)
    tree = get_tree(config,seed)
    digest = hashlib.sha256(tree.describe().encode()).hexdigest()
    updates = len(audit)
    fallbacks = sum(r["mechanism"]=="fallback_logtilt" for r in audit)
    assert updates == 240
    root = tree.root_document_distribution
    children = root.derivations
    try:
        root.derivations = []
        root_hash = hashlib.sha256(tree.describe().encode()).hexdigest()
    finally:
        root.derivations = children
    historical = reproduction / f"outputs/r16_exp3/rerun/results/config{config}_seed{seed}/verified.json"
    if historical.exists():
        assert digest == json.loads(historical.read_text())["model_description_sha256"], (config,seed)
    nodes = [tree.root_document_distribution]
    for _ in range(4):
        nodes = [c for n in nodes for c in n.derivations]
    assert len(nodes)==16
    vocab = sorted({s for bank in tree.wordpos_dists for dist in bank.pos_word_dists.values() for s in dist.states})
    assert all(s.isascii() and s.isalpha() and s.islower() for s in vocab)
    words = {word: i for i,word in enumerate(vocab)}
    leaves = [law.Leaf(node,tree.pos_list,words) for node in nodes]
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        f = law.compile_forward(scratch)
        # Native generation / independent forward recurrence / bin-probability checks.
        random.seed(BASE_SEED + seed + config)
        np.random.seed(BASE_SEED + seed + config)
        check = law.validate(nodes[0],leaves[0],words,f)
        scores = np.empty((16,DRAWS,16))
        for i,leaf in enumerate(leaves):
            rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED,seed,config,i]))
            data = leaf.simulate(DRAWS,rng)
            for j,target in enumerate(leaves):
                scores[i,:,j] = target.score(data,f)
        assert np.isfinite(scores).all(), (config,seed)
    temp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(temp, scores=scores,seed=seed,config=config,hash=digest,
                        validation=json.dumps(check),root_hash=root_hash,updates=updates,fallbacks=fallbacks,
                        runtime=time.monotonic()-start)
    temp.replace(dest)
    return dest.name

def launch():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reproduction", type=Path, default=HERE.parent)
    parser.add_argument("--out", type=Path, default=HERE/"scores")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--benchmark",action="store_true")
    args=parser.parse_args()
    assert os.environ.get("PYTHONHASHSEED")=="0", "Start with PYTHONHASHSEED=0"
    args.out.mkdir(parents=True,exist_ok=True)
    pairs=[(args.reproduction.resolve(),args.out.resolve(),s,c) for s in SEEDS for c in CONFIGS]
    if args.benchmark:
        pairs=pairs[:1]
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs={pool.submit(compute,t):t for t in pairs}
        failed=[]
        for i,job in enumerate(as_completed(jobs)):
            try:
                print(i+1,job.result(),round(time.monotonic()-start,1),flush=True)
            except Exception as exc:
                t=jobs[job]
                failed.append((t[-2:],repr(exc)))
                print("FAILED",failed[-1],flush=True)
        if failed:
            raise RuntimeError(f"Unfinished configurations: {failed}")
if __name__=="__main__":
    launch()
