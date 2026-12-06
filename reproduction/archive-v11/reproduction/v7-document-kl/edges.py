"""Directed full-document KL on all 240 edges among previously designated leaves."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from run import BATCH, DRAWS, HERE, MODELS, SCREEN, SEED, Leaf, compile_forward, load_state, count_adjustment


def evaluate(model, f):
    info = json.loads((SCREEN/f'results/{model}/state.json').read_text())
    tree, _ = load_state((HERE.parent/f'upload/model_#{model}').read_bytes())
    root = tree.root_document_distribution
    selected = {root.name:root}
    for path in info['evaluated_leaves']:
        node = root
        for index in path.split('.#')[1:]:
            node = node.derivations[int(index)-1]
            selected[node.name] = node
    assert len(selected) == 31
    wordset = {word for bank in tree.wordpos_dists for dist in bank.pos_word_dists.values() for word in dist.states}
    vocabulary = {w:i for i,w in enumerate(sorted(wordset))}
    laws = {name:Leaf(node,tree.pos_list,vocabulary) for name,node in selected.items()}
    rows = []
    for i, name in enumerate(sorted(selected)):
        node, law = selected[name], laws[name]
        children = sorted(c.name for c in node.derivations if c.name in selected)
        if not children:
            continue
        assert len(children) == 2
        depth = name.count('.#')
        step = info['initial_scale']/info['decay']**depth
        rng = np.random.default_rng(np.random.SeedSequence([SEED,model,i,1]))
        observations = []
        for j in range(0,DRAWS,BATCH):
            data = law.simulate(min(BATCH,DRAWS-j),rng)
            origin_score = law.score(data, f)
            sent_totals = np.bincount(data.sentence_docs, minlength=len(data.paragraphs))
            ratio = []
            for child in children:
                q = laws[child]
                correction, _ = count_adjustment(data.paragraphs, sent_totals, law.a, law.b, q.a, q.b)
                ratio.append(origin_score-q.score(data,f)+correction)
            observations.append(np.stack(ratio,axis=1))
        estimates = np.concatenate(observations)
        for k,child in enumerate(children):
            q = laws[child]
            _, count = count_adjustment(1, 1, law.a, law.b, q.a, q.b)
            r = estimates[:,k]
            rows.append(dict(model=model,parent=name,child=child,edge_depth=depth+1,step=step,
                             paragraph_rate=law.a, sentence_rate=law.b, estimated_document_KL=r.mean(),
                             MC_SE=r.std(ddof=1)/np.sqrt(len(r)), exact_count_bound=count))
    assert len(rows) == 30
    pd.DataFrame(rows).to_csv(HERE/f'edges_{model}.csv',index=False)


def summarize():
    combined = pd.concat(pd.read_csv(HERE/f'edges_{model}.csv') for model in MODELS)
    assert len(combined) == 240
    combined.to_csv(HERE/'edges.csv',index=False)
    sub = combined.query('step==2 and edge_depth==1')
    print(sub[['model','estimated_document_KL','MC_SE','exact_count_bound']].to_string(index=False))
    print(combined.groupby('edge_depth')[['estimated_document_KL','exact_count_bound']].median().to_string())
    print('total bounds check failures beyond 4SE',
          (combined.estimated_document_KL+4*combined.MC_SE < combined.exact_count_bound).sum())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--model', type=int, choices=MODELS)
    args=parser.parse_args()
    if args.model is None:
        summarize()
    else:
        with tempfile.TemporaryDirectory() as tmp:
            evaluate(args.model, compile_forward(tmp))
