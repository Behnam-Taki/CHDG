"""Stratified document resampling on fixed held-out predictions; preserve all repeats."""
import numpy as np
import pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parent
M = HERE.parents[1]
R = M/'reproduction'
policies = pd.read_csv(R/'decision-rule/policy_predictions.csv.gz')
topics = pd.read_csv(R/'control-checks/sibling_topic_controls.csv').query('topic_changes == 0')
multi = pd.read_csv(R/'error-depth/leaf_predictions.csv.gz')
print('Tree labels in multiclass rows:',multi.run.unique())
rng = np.random.default_rng(73922)
draws = 10000
rows = []
for name,folder in [('default42',M/'chdg-text'),('default43',M/'chdg-text/default-43'),('cfgA',M/'chdg-text/config-A')]:
    ts = pd.read_json(folder/'texts.jsonl',lines=True,convert_dates=False).copy()
    ts['batch'] = (ts.generated_at.str[:10]=='2026-11-15') if name=='default42' else False
    leaves = ts[['key','node_id','batch']]
    keys = topics.loc[topics.corpus==name,'task']
    binary = policies[(policies.corpus==name)&policies.pair_id.isin(keys)].rename(columns={'doc_id':'key'})
    assert binary.key.nunique()==len(binary)
    binary = binary[['key','correct']].rename(columns={'correct':'matched_topic'})
    tree_id=ts.tree_id.unique().item()
    tri=multi.loc[multi.tree_id==tree_id].copy()
    assert tri.groupby('key').size().eq(3).all() and tri.key.nunique()==800
    tri['leaf_accuracy']=tri.error_level.eq(0)
    tri['sibling_errors']=tri.error_level.eq(1)
    tri['errors']=tri.error_level.gt(0)
    tri=tri.groupby('key')[['leaf_accuracy','errors','sibling_errors']].mean().reset_index()
    for tag,input_frame,columns in [('binary',binary,['matched_topic']),('multiclass',tri,['leaf_accuracy','errors','sibling_errors'])]:
        frame=input_frame.merge(leaves,on='key',validate='one_to_one')
        sums=np.zeros((draws,len(columns)))
        for _,sub in frame.groupby(['node_id','batch'],sort=True):
            values=sub[columns].to_numpy(dtype=float)
            n=len(values)
            sums += values[rng.integers(0,n,(draws,n))].sum(axis=1)
        estimates=sums/len(frame)
        reported={'matched_topic':estimates[:,0]} if tag=='binary' else {
            'leaf_accuracy':estimates[:,0],'sibling_share_errors':sums[:,2]/sums[:,1]}
        for quantity,statistic in reported.items():
            lo,hi=np.quantile(statistic,[.025,.975])
            rows.append(dict(corpus=name,quantity=quantity,unique_documents=len(frame),lower=lo,upper=hi))
pd.DataFrame(rows).to_csv(HERE/'prediction_resampling.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
