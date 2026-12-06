"""Instantiate symbolic generators on the retained corpus paths and score two counts."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln, pdtr, pdtrc
from scipy.stats import poisson

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CODE=ROOT/'outputs/exp1_revision_runs/code'
sys.path.insert(0,str(CODE))
from model import SyntheticGeneratorModel
from pilot_repair import AUDIT,install

CFG=json.loads((HERE/'protocol.json').read_text())
CORPORA=CFG['corpora']
DEPTH={'wos':2,'amazon':3,'dbpedia':3,'scihtc':4}
SUPPORT={'wos':110,'amazon':105,'dbpedia':213,'scihtc':151}
FILES={'wos':'outputs/real_comparison/data/selected_external_records.csv','amazon':'outputs/real_extensions/amazon/selected_records.csv','dbpedia':'outputs/real_extensions/dbpedia/selected_records.csv','scihtc':'outputs/real_extensions/scihtc_depth4/selected_records.csv'}


def fetch_paths(corpus):
    p=ROOT/FILES[corpus]
    if p.exists():
        fields=['class_id','class_path']+(['condition'] if corpus=='wos' else [])
        data=pd.read_csv(p,usecols=fields)
        if corpus=='wos': data=data[data.condition=='wos']
        data=data[['class_id','class_path']].drop_duplicates().sort_values('class_id')
    else:
        data=pd.read_csv(HERE/'retained_paths.csv')
        data=data.loc[data.corpus==corpus,['class_id','class_path']].sort_values('class_id')
    result=[(int(r.class_id),tuple(json.loads(r.class_path))) for r in data.itertuples()]
    assert len(result)==len(dict(result))==len({p for _,p in result})==SUPPORT[corpus]
    assert all(len(p)==DEPTH[corpus] for _,p in result)
    return result


def rates(node):
    return node.length_dist.lam,node.text_distribution.length_dist.lam


def direct(u,v):
    """Independent double numerical sum of the joint laws for validation."""
    a,b=u; c,d=v
    total=0.
    for x in range(int(poisson.ppf(1-1e-13,max(a,c)))+1):
        k=x+1
        t=np.arange(int(poisson.ppf(1-1e-13,k*max(b,d)))+1)
        total+=np.maximum(poisson.pmf(x,a)*poisson.pmf(t,k*b),
                          poisson.pmf(x,c)*poisson.pmf(t,k*d)).sum()
    return .5*total


def count_accuracy(u,v):
    """One Poisson crossing per paragraph count; batches contain leaf pairs."""
    a,b=u.T; c,d=v.T
    nmax=int(poisson.ppf(1-1e-13,max(a.max(),c.max())))
    n=np.arange(nmax+1)[None,:];k=n+1
    lp=n*np.log(a[:,None])-a[:,None]-gammaln(n+1)
    lq=n*np.log(c[:,None])-c[:,None]-gammaln(n+1)
    p,q=np.exp(lp),np.exp(lq)
    equal=b==d
    result=.5*np.maximum(p,q).sum(axis=1)
    idx=~equal
    if idx.any():
        bb=b[idx,None];dd=d[idx,None]
        cr=np.floor((lq[idx]-lp[idx]+k*(bb-dd))/np.log(bb/dd))
        above=cr>=0; lim=np.maximum(cr,0)
        pl=np.where(above,pdtr(lim,k*bb),0); pr=np.where(above,pdtrc(lim,k*bb),1)
        ql=np.where(above,pdtr(lim,k*dd),0); qr=np.where(above,pdtrc(lim,k*dd),1)
        result[idx]=.5*np.where(bb<dd,p[idx]*pl+q[idx]*qr,p[idx]*pr+q[idx]*ql).sum(axis=1)
    return result


def sha(txt):return hashlib.sha256(txt.encode()).hexdigest()


def evaluate(task):
    corpus,seed=task
    pairs=fetch_paths(corpus)
    ordered_paths=[p for _,p in pairs];D=DEPTH[corpus]
    pyhash=os.environ.get('PYTHONHASHSEED')
    if pyhash!='0':raise RuntimeError('Set PYTHONHASHSEED=0 before launching')
    children=defaultdict(set)
    for path in ordered_paths:
        for j in range(D):children[path[:j]].add(path[:j+1])
    random.seed(seed);np.random.seed(seed);install();AUDIT.clear()
    model=SyntheticGeneratorModel(['noun','adj','adv','verb'],2)
    root=model.root_document_distribution
    initial=sha(model.describe())
    nodes={():root}
    levels=[()]; edge_checks=[]; maxerr=0.
    with open(os.devnull,'w') as sink,redirect_stdout(sink):
        for j in range(D):
            newlevel=[]
            scale=2/4**j
            for parent in levels:
                for key in sorted(children[parent]):
                    node=nodes[parent].derivate(distance_scale=scale)
                    assert node is nodes[parent].derivations[-1] and node.name==nodes[parent].name+'.#'+str(len(nodes[parent].derivations))
                    nodes[key]=node
                    pp=np.array(rates(nodes[parent]));qq=np.array(rates(node))
                    kl=qq-pp+pp*np.log(pp/qq)
                    maxerr=max(maxerr,abs(kl-scale).max())
                    edge_checks.append([j+1,scale,*kl])
                    newlevel.append(key)
            levels=newlevel
    assert len(levels)==SUPPORT[corpus] and set(levels)==set(ordered_paths)
    assert all(len(nodes[p].derivations)==len(kids) for p,kids in children.items())
    assert all(not nodes[p].derivations for p in levels)
    source=sorted((p for p in nodes if len(p)<D),key=lambda x:(len(x),x))
    fan=[len(children[p]) for p in source]
    rs=np.array([rates(nodes[p]) for p in ordered_paths],float)
    ii,jj=np.triu_indices(len(rs),1)
    scores=np.concatenate([count_accuracy(rs[ii[n:n+256]],rs[jj[n:n+256]]) for n in range(0,len(ii),256)])
    assert np.all(np.isfinite(scores)) and scores.min()>.5-1e-12 and scores.max()<1+1e-12
    # Validate tails, boundary ties and orientation against independent direct enumeration.
    samples=np.unique(np.rint(np.linspace(0,len(ii)-1,7)).astype(int))
    residuals=[abs(scores[m]-direct(rs[ii[m]],rs[jj[m]])) for m in samples]
    assert max(residuals)<1e-10
    depths=[next(D-j for j,(a,b) in enumerate(zip(ordered_paths[i],ordered_paths[k])) if a!=b) for i,k in zip(ii,jj)]
    table=pd.DataFrame({'corpus':corpus,'seed':seed,'class_i':[pairs[i][0] for i in ii],
                        'class_j':[pairs[j][0] for j in jj],'lca_level':depths,'count_accuracy':scores})
    tb=table.groupby('lca_level').count_accuracy.agg(['size','mean','min','max']).reset_index()
    tb.insert(0,'seed',seed);tb.insert(0,'corpus',corpus)
    tb.to_csv(HERE/f'profile_{corpus}_{seed}.csv',index=False)
    table.to_csv(HERE/f'pairs_{corpus}_{seed}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    leafrows=[{'corpus':corpus,'seed':seed,'class_id':i,'generator_leaf':nodes[p].name,'paragraph_rate':a,'sentence_rate':b} for (i,p),(a,b) in zip(pairs,rs)]
    pd.DataFrame(leafrows).to_csv(HERE/f'rates_{corpus}_{seed}.csv',index=False)
    audit={'corpus':corpus,'seed':seed,'root_sha256':initial,'depth':D,'leaves':len(rs),'edges':len(nodes)-1,
           'internal_nodes':len(source),'unary_nodes':fan.count(1),'min_fanout':min(fan),'max_fanout':max(fan),
           'distinct_pairs':len(ii),'max_count_direct_residual_7_checks':max(residuals),'max_poisson_edge_kl_residual':maxerr,
           'counts_by_level':Counter(e[0] for e in edge_checks),'categorical_updates':len(AUDIT),'categorical_routes':Counter(e['mechanism'] for e in AUDIT)}
    assert np.all(np.array(edge_checks)[:,1]==2/4**(np.array(edge_checks)[:,0]-1))
    (HERE/f'audit_{corpus}_{seed}.json').write_text(json.dumps(audit,indent=2))
    print(corpus,seed,tuple(tb['mean'].round(4)),flush=True)
    return audit


def main():
    path_rows=[dict(corpus=c,class_id=i,class_path=json.dumps(p,ensure_ascii=False),source=FILES[c]) for c in CORPORA for i,p in fetch_paths(c)]
    pd.DataFrame(path_rows).to_csv(HERE/'retained_paths.csv',index=False)
    tasks=list(itertools.product(CORPORA,CFG['seeds']))
    with ProcessPoolExecutor(max_workers=4) as pool: audits=list(pool.map(evaluate,tasks))
    assert all(len({a['root_sha256'] for a in audits if a['seed']==s})==1 for s in CFG['seeds'])
    profiles=pd.concat([pd.read_csv(HERE/f'profile_{c}_{s}.csv') for c,s in tasks])
    profiles.to_csv(HERE/'count_profiles_by_tree.csv',index=False)
    srows=[]
    for c,df in profiles.groupby('corpus',sort=False):
        pivot=df.pivot(index='seed',columns='lca_level',values='mean')
        diffs=pivot.diff(axis=1).iloc[:,1:]
        gap=pivot.iloc[:,-1]-pivot.iloc[:,0]
        sr={'corpus':c,'leaves':SUPPORT[c],'depth':DEPTH[c],'seed_blocks':len(pivot),'total_pairs_per_tree':sum(df.groupby('lca_level')['size'].first()),
            **{f'level_{x}':pivot[x].mean() for x in pivot.columns},'strict_trees':int((diffs>0).all(axis=1).sum()),'root_above_siblings':int((gap>0).sum()),'min_gap':gap.min(),'max_gap':gap.max()}
        srows.append(sr)
    pd.DataFrame(srows).to_csv(HERE/'topology_transfer_summary.csv',index=False)
    (HERE/'checks.json').write_text(json.dumps(audits,indent=2))
    print(pd.DataFrame(srows).to_string(index=False),flush=True)


if __name__=='__main__':main()
