"""Evaluate eight additional frozen generators on a common sixteen-leaf panel."""
import argparse
import csv
import hashlib
import itertools
import json
import os
import random
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = json.loads((HERE / "protocol.json").read_text())
sys.path.insert(0, str(HERE))
from decode import load_state
import compare_trees as estimator
import numpy as np
from openpyxl import load_workbook


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def obtain_topology(node, arity, remaining):
    if remaining == 0:
        assert not node.derivations
        return [node.name]
    assert len(node.derivations) == arity
    leaves = []
    for k, child in enumerate(node.derivations, 1):
        assert child.name == f"{node.name}.#{k}"
        leaves.extend(obtain_topology(child, arity, remaining - 1))
    return leaves


def retain(node, arity, rng):
    if not node.derivations:
        return [node.name]
    indices = list(range(2)) if arity == 2 else sorted(rng.sample(range(arity), 2))
    return [leaf for i in indices for leaf in retain(node.derivations[i], arity, rng)]


def level(a,b):
    a_parts,b_parts=a.split('.')[1:],b.split('.')[1:]
    return next((len(a_parts)-i for i,(x,y) in enumerate(zip(a_parts,b_parts)) if x!=y),0)


def run(model_id):
    started = time.monotonic()
    assert model_id in CONFIG["models"]
    dest = HERE / "results" / str(model_id)
    dest.mkdir(exist_ok=True, parents=True)
    wb=load_workbook(ROOT / "upload/models_config.xlsx", read_only=True, data_only=True)
    reg=[row for row in wb["Sheet1"].values if row[0] == f"model_#{model_id}"]
    wb.close()
    assert len(reg)==1
    npos,banks,depth,arity,scale,decay = reg[0][1:7]
    assert depth==4 and arity in [2,3]
    raw=(ROOT / f"upload/model_#{model_id}").read_bytes()
    with ZipFile(ROOT / "upload/Synthetic-Data-Generator-main.zip") as z:
        archive_same=raw==z.read(f"Synthetic-Data-Generator-main/saved_models/model_#{model_id}")
    assert archive_same
    model,audit=load_state(raw)
    assert len(model.pos_list)==npos and len(model.wordpos_dists)==banks
    original=obtain_topology(model.root_document_distribution, arity, depth)
    paths=retain(model.root_document_distribution,arity,random.Random(477041))
    assert len(set(paths))==16 and set(paths).issubset(set(original))
    schedule = [(a,b) for a,b in itertools.combinations_with_replacement(range(16),2)]
    assert all(level(paths[a],paths[b])==estimator.height(a,b) for a,b in schedule)
    report=dict(model_id=model_id,sha256=hashlib.sha256(raw).hexdigest(),matches_input_archive=archive_same,
        n_pos=npos,banks=banks,initial_scale=scale,decay=decay,arity=arity,depth=depth,eligible_leaves=len(original),
        evaluated_leaves=paths,**audit)
    write_json(dest/'state.json', report)
    print(f'{model_id} decoded {len(original)} leaves, evaluating {len(paths)}',flush=True)
    estimator.load_original_evaluator()
    extractor=estimator.LanguageAgnosticFeatureExtractor()
    groups,collections={},[]
    for slot,path in enumerate(paths):
        for group in range(2):
            seed=84001*1000+1000000+11*slot+group
            random.seed(seed)
            np.random.seed(seed)
            docs=[model.root_document_distribution.generate_sample(path) for _ in range(100)]
            collection=estimator.Collection(docs,extractor)
            groups[(slot,group)]=collection
            collections.append(dict(slot=slot,path=path,group=group,seed=seed,documents=len(docs),characters=sum(map(len,docs)),distinct_texts=len(set(docs)),sha256=collection.hash))
        if slot%4==3: print(f'{model_id}: {slot+1} leaves generated',flush=True)
    estimator.save_csv(dest/'collections.csv', collections)
    rows=[]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for a,b in schedule:
            score=estimator.pair_eval(groups[a,0],groups[b,int(a==b)],(a,b)==(0,4))
            rows.append(dict(model_id=model_id,lca_level=level(paths[a],paths[b]),a=paths[a],b=paths[b],**score))
    assert Counter(r['lca_level'] for r in rows)=={0:16,1:8,2:16,3:32,4:64}
    estimator.save_csv(dest/'pairs.csv',rows)
    report.update(pairs=len(rows),documents=sum(c['documents'] for c in collections),warnings=dict(Counter(str(w.message) for w in caught)),train_test_colliding_pairs=sum(r['train_test_distinct_text_collisions']>0 for r in rows),max_distinct_collisions_in_pair=max(r['train_test_distinct_text_collisions'] for r in rows),native_evaluator_check_paths=[paths[0],paths[4]],elapsed_seconds=time.monotonic()-started)
    write_json(dest/'verified.json',report)
    print(f'{model_id} complete in {report["elapsed_seconds"]:.1f}s',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('model',type=int)
    run(parser.parse_args().model)
