"""Conditional document bootstrap with corpus centring recomputed in each draw."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'chdg-text'
FOLDERS = {"default42": DATA, "default43": DATA/'default-43', "cfgA": DATA/'config-A'}
B = 2000
SEED = 271828


def leaf_distances(ordered, gram, counts):
    """Each row of counts specifies one resample, in contiguous 50-document leaf blocks."""
    totals = counts.sum(axis=1, keepdims=True)
    centre = (counts @ ordered) / totals
    dot_centre = (counts @ gram) / totals
    norm_centre_sq = np.einsum('bi,bi->b',centre,centre)[:,None]
    adjusted_norm = np.sqrt(1 - 2 * dot_centre + norm_centre_sq)
    weights = counts / adjusted_norm
    leaf_means = []
    for start in range(0, len(ordered), 50):
        sub = weights[:, start:start+50]
        leaf_means.append((sub @ ordered[start:start+50] - sub.sum(axis=1)[:,None]*centre) / 50)
    leaf_means = np.stack(leaf_means, axis=1)
    cosines = leaf_means @ leaf_means.transpose(0,2,1)
    i, j = np.triu_indices(16, k=1)
    return 1 - cosines[:,i,j]


def metrics(frame, dist):
    out=[]
    ranks_raw = rankdata(dist, axis=1)
    y = ranks_raw - ranks_raw.mean(axis=1,keepdims=True)
    within = ranks_raw.copy()
    for level in range(1,5):
        ix = (frame.level == level).to_numpy()
        within[:,ix] -= within[:,ix].mean(axis=1,keepdims=True)
    for predictor in ['level','full_distance','topic_distance','subset_distance']:
        x=rankdata(frame[predictor].round(10).to_numpy())
        cx=x-x.mean()
        rho=(y @ cx)/(np.linalg.norm(cx)*np.linalg.norm(y,axis=1))
        out.append(pd.DataFrame(dict(predictor=predictor,scope='overall',rho=rho)))
        if predictor=='level':
            continue
        for level in range(1,5):
            ix=(frame.level == level).to_numpy()
            x[ix] -= x[ix].mean()
        rho=(within @ x)/(np.linalg.norm(x)*np.linalg.norm(within,axis=1))
        out.append(pd.DataFrame(dict(predictor=predictor,scope='within_level',rho=rho)))
    return pd.concat(out,ignore_index=True)


def main():
    pair_ledger=pd.read_csv(HERE/'projected_leaf_pairs.csv')
    rows=[]
    for (name, folder), child_seed in zip(FOLDERS.items(),np.random.SeedSequence(SEED).spawn(3),strict=True):
        records={r['key']:r for r in (json.loads(line) for line in (folder/'texts.jsonl').open())}
        tree=json.loads((folder/'tree.json').read_text())
        with np.load(folder/'embeddings.npz',allow_pickle=False) as z:
            keys=z['keys']
            assert len(records)==len(keys)==len(set(keys))==800 and set(keys)==set(records)
            assert set(z['tree_ids'])=={tree['tree_id']}
            assert all(records[k]['text']==t and records[k]['tree_id']==tree['tree_id']
                       for k,t in zip(keys,z['texts'],strict=True))
            order=np.argsort(keys)
            keys=keys[order]
            vec=z['vecs'][order].astype(float)
        grouping=np.array([records[k]['node_id'] for k in keys])
        leaves=sorted(set(grouping))
        assert list(grouping)==list(np.repeat(leaves,50))
        part=pair_ledger[pair_ledger.corpus==name].sort_values(['leaf_a','leaf_b'])
        i,j=np.triu_indices(16,k=1)
        assert list(part.leaf_a)==[leaves[k] for k in i] and list(part.leaf_b)==[leaves[k] for k in j]
        vec/=np.linalg.norm(vec,axis=1,keepdims=True)
        gram=vec @ vec.T
        base=leaf_distances(vec,gram,np.ones((1,len(vec))))
        assert np.allclose(base[0],part.text_distance,atol=1e-10,rtol=0)
        base_values=metrics(part,base).rename(columns={'rho':'estimate'})
        strata={}
        for idx,k in enumerate(keys):
            r=records[k]
            batch=(r['generated_at'][:10]=='2026-11-15') if name=='default42' else False
            strata.setdefault((r['node_id'],batch),[]).append(idx)
        rng=np.random.default_rng(child_seed)
        counts=np.zeros((B,len(vec)),dtype=np.int16)
        for ids in strata.values():
            counts[:,ids]=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=B)
        assert np.all(counts.reshape(B,16,50).sum(axis=2)==50)
        draws=[]
        for block in np.array_split(counts,B//25):
            draws.append(metrics(part,leaf_distances(vec,gram,block)))
        bootstrap=pd.concat(draws,ignore_index=True)
        q=bootstrap.groupby(['scope','predictor']).rho.quantile([.025,.975]).unstack()
        q.columns=['q025','q975']
        merged=base_values.merge(q,on=['scope','predictor'],validate='one_to_one')
        merged['corpus']=name
        merged['draws']=B
        rows.append(merged)
    results=pd.concat(rows,ignore_index=True)
    results.to_csv(HERE/'geometry_document_intervals.csv',index=False)
    print(results[['corpus','scope','predictor','estimate','q025','q975']].round(3).to_string(index=False))


if __name__=='__main__':
    main()
