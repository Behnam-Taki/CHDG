"""Check run provenance, archive length limits, local geometry and within-tree sensitivity."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
M = HERE.parents[1]
sys.path.insert(0, str(M / 'reproduction/config-a-embeddings'))
from table4_embeddings import load_corpus, lca_level

def geometry_grid():
    data = pd.read_csv(M / 'figure-data/figure_7_grid.csv')
    accepted = data.loc[data.passed.eq(True)].copy()
    assert len(data) == 105 and len(accepted) == 80
    rows = []
    for decay, group in accepted.groupby('decay'):
        for level in (1, 2):
            depth = 4 - level
            ratio = group[f'theta_lca{depth}'] / (group.root_scale / decay**depth)
            rows.append(dict(decay=decay, level=level, valid_trees=len(group),
                             observed=ratio.mean(), orthogonal=np.sqrt(2*sum(decay**(-2*j) for j in range(level)))))
    pd.DataFrame(rows).to_csv(HERE/'geometry_benchmark.csv', index=False)

def audit_runs(name, folder):
    rec = pd.read_json(folder/'texts.jsonl', lines=True, convert_dates=False)
    assert len(rec)==rec.key.nunique()==800
    rec['date'] = rec.generated_at.str[:10]
    rec['branch'] = rec.node_id.str.split('.').str.get(1)
    rec['batch'] = np.where(rec.date.eq('2026-11-15'), 'replacement', 'earlier') if name=='default42' else 'single session'
    rec['words'] = rec.text.str.findall(r'\w+').str.len()
    target = rec.prompt.str.extract(r'"length_words"\s*:\s*(\d+)',expand=False).astype(int)
    ratio = rec.text.str.split().str.len()/target
    char = rec.text.str.len()
    runs = rec.groupby(['batch','branch','node_id']).agg(n=('key','size'),words=('words','mean')).reset_index()
    runs.insert(0,'corpus',name)
    return runs, dict(corpus=name, first=rec.date.min(), last=rec.date.max(),n=len(rec),
                      min_chars=int(char.min()),max_chars=int(char.max()),
                      min_length_ratio=ratio.min(),max_length_ratio=ratio.max(),
                      metadata_combinations=len(rec[['provider','model','effort','fast']].drop_duplicates()))

def omitted_families(name, folder):
    vectors, nodes, leaves, _ = load_corpus(folder,name)
    unit = vectors / np.linalg.norm(vectors,axis=1,keepdims=True)
    parent = np.array([n.rsplit('.',1)[0] for n in nodes])
    out = []
    for excluded in sorted(set(parent)):
        keep = parent != excluded
        z = unit[keep] - unit[keep].mean(axis=0)
        z /= np.linalg.norm(z,axis=1,keepdims=True)
        n = nodes[keep]
        pair = np.triu_indices(len(n),1)
        distance = (1-z@z.T)[pair]
        ln,ids = np.unique(n, return_inverse=True)
        level = np.array([[lca_level(a,b) for b in ln] for a in ln])[ids[pair[0]],ids[pair[1]]]
        within = np.sort(distance[level==0])
        assert len(within)==14*1225
        for h in range(1,5):
            d = distance[level==h]
            lower = np.searchsorted(within,d,side='left').sum()
            upper = np.searchsorted(within,d,side='right').sum()
            out.append(dict(corpus=name,excluded_family=excluded,level=h,
                            mean_distance=d.mean(),auc=(lower+upper)/(2*len(d)*len(within))))
    return out

if __name__=='__main__':
    geometry_grid()
    run_rows, audits, sensitivity = [], [], []
    data = M/'chdg-text'
    for name, path in [('default42',data),('default43',data/'default-43'),('configA',data/'config-A')]:
        runs, audit = audit_runs(name,path)
        run_rows.append(runs)
        audits.append(audit)
        sensitivity.extend(omitted_families(name,path))
    pd.concat(run_rows).to_csv(HERE/'generating_batches.csv',index=False)
    pd.DataFrame(audits).to_csv(HERE/'retained_length_and_dates.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(HERE/'embedding_family_omissions.csv',index=False)
