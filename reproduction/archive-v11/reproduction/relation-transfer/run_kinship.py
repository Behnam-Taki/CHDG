"""Transfer of a text-pair verifier to sibling neighbourhoods in the official SciHTC test split."""
import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
RUNS = {'default42':'73756e66c6783006','default43':'606a95f376c57634','cfgA':'c73f87b07f812ba0'}
FEATURES = ('word_cosine','char_cosine','delta_log_words','delta_ending_marks',
            'delta_commas_colons','delta_digit_fraction','delta_uppercase_fraction')
WORD_MAP = HashingVectorizer(n_features=2**18,alternate_sign=False,norm='l2')
CHAR_MAP = HashingVectorizer(n_features=2**18,alternate_sign=False,norm='l2',analyzer='char_wb',ngram_range=(3,5))
TOKEN = re.compile(r'\b\w+\b')


def sha(value):
    return hashlib.sha256(value.encode('utf8')).hexdigest()


def order_key(row):
    return sha('CHDG-verifier-v1|' + row['id'])


def valid_text(s):
    return s and not any(0xDC80 <= ord(c) <= 0xDCFF for c in s)


def source_records(path, tree):
    rows=[json.loads(l) for l in path.read_text(encoding='utf8').splitlines() if l.strip()]
    assert {r['tree_id'] for r in rows}=={tree} and len(rows)==800
    by=defaultdict(list)
    for r in rows:
        leaf=r['node_id']
        by[leaf].append({'id':r['key'],'text':r['text'].strip(),'leaf':leaf})
    assert len(by)==16 and all(len(v)==50 for v in by.values())
    return {k:sorted(v,key=order_key) for k,v in by.items()}


def read_target(folder, design):
    """Reconstruct original train records; quarantine every train/dev text hash from testing."""
    train_manifest=pd.read_csv(design/'train_candidates.csv.gz',dtype={'id':str})
    selected={r.id:r for r in train_manifest.itertuples()}
    path_to_leaf={tuple(json.loads(r.class_path)):int(r.class_id) for r in train_manifest.itertuples()}
    conflict=set(pd.read_csv(design/'conflicting_hashes.csv').text_sha256)
    exclusions=set(conflict)
    other_ids=set()
    indexed_train=defaultdict(list)
    for part in ('train','dev'):
        with (folder/f'{part}_title_abstract_keywords.csv').open(encoding='utf-8-sig',errors='surrogateescape',newline='') as f:
            for index,r in enumerate(csv.DictReader(f)):
                doc=r['id'].strip()
                other_ids.add(doc)
                text=r['Abstract'].strip()
                if not valid_text(text):
                    continue
                h=sha(text)
                exclusions.add(h)
                if part=='train' and doc in selected:
                    row=selected[doc]
                    assert row.source_record_index0==index and row.text_sha256==h
                    indexed_train[row.class_id].append({'id':doc,'text':text,'leaf':row.class_id})
    assert len(indexed_train)==94 and all(len(v)==50 for v in indexed_train.values())
    label={}
    test_label_ids=set()
    with (folder/'test_ids_all_categories.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            identifier=r['id'].strip()
            assert identifier and identifier not in test_label_ids
            test_label_ids.add(identifier)
            path=tuple(s.strip() for s in r['Category'].split('->'))
            if path[0]=='CCS' and len(path)>=5 and not any('~' in x for x in path):
                leaf=path_to_leaf.get(path[1:5])
                if leaf is not None: label[r['id'].strip()]=leaf
    indexed_test=defaultdict(list)
    test_paper_ids=set()
    with (folder/'test_title_abstract_keywords.csv').open(encoding='utf-8-sig',errors='surrogateescape',newline='') as f:
        for r in csv.DictReader(f):
            doc=r['id'].strip()
            assert doc and doc not in test_paper_ids
            test_paper_ids.add(doc)
            if doc not in label or doc in other_ids:
                continue
            t=r['Abstract'].strip()
            if valid_text(t) and sha(t) not in exclusions:
                indexed_test[label[doc]].append({'id':doc,'text':t,'leaf':label[doc]})
                exclusions.add(sha(t))
    assert test_paper_ids==test_label_ids
    pairs=pd.read_csv(design/'neighbourhoods.csv')
    by_leaf={v:k for k,v in path_to_leaf.items()}
    train,test={},{}
    report=[]
    for r in pairs.itertuples():
        a,b=r.class_a,r.class_b
        parent=by_leaf[a][:-1]
        assert by_leaf[b][:-1]==parent
        first=sorted(indexed_test[a],key=order_key); second=sorted(indexed_test[b],key=order_key)
        blocks=min(len(first),len(second))//4
        report.append(dict(pair=r.pair_id,first=a,second=b,parent=json.dumps(parent),available_a=len(first),
                           available_b=len(second),blocks=blocks,test_pairs=4*blocks))
        if blocks:
            test[r.pair_id]=(first[:4*blocks],second[:4*blocks],json.dumps(parent))
            train[r.pair_id]=(sorted(indexed_train[a],key=order_key)[:4],
                              sorted(indexed_train[b],key=order_key)[:4],json.dumps(parent))
    return train,test,pd.DataFrame(report)


def descriptors(text):
    n=max(len(TOKEN.findall(text)),1)
    length=max(len(text),1)
    return [np.log1p(n),sum(text.count(c) for c in '.?!')/n,sum(text.count(c) for c in ',;:')/n,
            sum(c.isdigit() for c in text)/length,sum(c.isupper() for c in text)/length]


def pair_features(by_group, training):
    inputs=[]; meta=[]
    for group,(left,right,parent) in by_group.items():
        records=left+right; texts=[r['text'] for r in records]
        n=len(left)
        assert len(right)==n
        if training:
            ij=list(combinations(range(2*n),2))
        else:
            assert n%4==0
            ij=[]
            for b in range(0,n,4):
                ij.extend([(b,b+1),(n+b,n+b+1),(b+2,n+b+2),(b+3,n+b+3)])
        ij=np.asarray(ij)
        i,j=ij.T
        lexical=[]
        for encoder in (WORD_MAP,CHAR_MAP):
            m=encoder.transform(texts)
            # Texts are unit normalised; the gram matrix contains cosine similarities.
            lexical.append((m @ m.T).toarray()[i,j])
        stats=np.array([descriptors(t) for t in texts])
        inputs.append(np.column_stack([*lexical,abs(stats[i]-stats[j])]))
        for a,b in ij:
            x,y=records[a],records[b]
            meta.append((group,parent,x['id'],y['id'],sha(x['text']),sha(y['text']),int(x['leaf']==y['leaf'])))
    return np.vstack(inputs),pd.DataFrame(meta,columns=['neighbourhood','parent','doc_a','doc_b','sha_a','sha_b','same_leaf'])


def neighbourhoods(raw):
    by=defaultdict(list)
    for leaf,rows in sorted(raw.items()):
        by[leaf.rsplit('.',1)[0]].append(rows)
    assert len(by)==8 and all(len(q)==2 for q in by.values())
    return {k:(v[0],v[1],k) for k,v in by.items()}


def fit_model(domains):
    xx=[];yy=[];ww=[]
    for x,df in domains:
        balance=df.groupby(['neighbourhood','same_leaf']).same_leaf.transform('size').to_numpy()
        weights=800 / (len(domains)*df.neighbourhood.nunique()*2*balance)
        xx.append(x); yy.extend(df.same_leaf);ww.extend(weights)
    x=np.vstack(xx)
    assert np.isclose(sum(ww),800)
    scale=StandardScaler().fit(x,sample_weight=ww)
    lr=LogisticRegression(C=1,max_iter=1000).fit(scale.transform(x),yy,sample_weight=ww)
    return scale,lr


def evaluate(test,scores):
    y=test.same_leaf.to_numpy()
    groups, gi=np.unique(test.parent,return_inverse=True)
    n=len(groups)
    assert all(len(np.unique(y[gi==i]))==2 for i in range(n))
    counts=np.bincount(gi)
    assert (np.bincount(gi[y==1])*2==counts).all()
    rng=np.random.default_rng(20261204)
    boot=rng.multinomial(n,np.full(n,1/n),size=2000)
    btot=boot@counts
    rows=[]; auc_boot={}; acc_boot={}
    for name,s in scores.items():
        s=np.array(s)
        positives=[s[(gi==i)&(y==1)] for i in range(n)]
        negatives=[np.sort(s[(gi==i)&(y==0)]) for i in range(n)]
        U=np.array([[.5*(np.searchsorted(v,u,side='left').sum()+np.searchsorted(v,u,side='right').sum()) for v in negatives] for u in positives])
        auc_boot[name]=np.einsum('bi,ij,bj->b',boot,U,boot)/(btot/2)**2
        auc=roc_auc_score(y,s)
        assert abs(auc-U.sum()/(len(y)/2)**2)<1e-12
        lo,hi=np.quantile(auc_boot[name],[.025,.975])
        entry=dict(model=name,n=len(y),parents=n,neighbourhoods=test.neighbourhood.nunique(),auc=auc,auc_lo=lo,auc_hi=hi)
        if name!='raw_word_cosine':
            balanced=balanced_accuracy_score(y,s>=.5)
            ok=(s>=.5)==y
            acc_boot[name]=(boot@np.bincount(gi,weights=ok))/btot
            lo,hi=np.quantile(acc_boot[name],[.025,.975])
            entry.update(balanced_accuracy=balanced,ba_lo=lo,ba_hi=hi)
        rows.append(entry)
    delta=[]
    for a,b in [('tstr_default42','raw_word_cosine'),('tstr_default42','chance'),('tstr_default42','real_four'),('source_plus_real_four','real_four')]:
        for metric,boots in [('auc',auc_boot),('balanced_accuracy',acc_boot)]:
            if b not in boots: continue
            diff=boots[a]-boots[b]
            lo,hi=np.quantile(diff,[.025,.975])
            pts={r['model']:r[metric] for r in rows if metric in r}
            delta.append(dict(left=a,right=b,metric=metric,difference=pts[a]-pts[b],lo=lo,hi=hi))
    return pd.DataFrame(rows),pd.DataFrame(delta)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in RUNS:ap.add_argument('--'+k,required=True,type=Path)
    ap.add_argument('--scihtc-dir',required=True,type=Path)
    ap.add_argument('--design',default=HERE/'design',type=Path)
    ap.add_argument('--output',default=HERE,type=Path)
    args=ap.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    sets={k:source_records(getattr(args,k),tree) for k,tree in RUNS.items()}
    train,test,eligibility=read_target(args.scihtc_dir,args.design)
    eligibility.to_csv(args.output/'eligibility.csv',index=False)
    tt,meta=pair_features(test,training=False)
    all_test_hash=pd.concat([meta.sha_a,meta.sha_b])
    all_test_id=pd.concat([meta.doc_a,meta.doc_b])
    assert all_test_hash.is_unique and all_test_id.is_unique and meta.same_leaf.mean()==.5
    tr=pair_features(train,training=True)
    real_ids=set(tr[1].doc_a) | set(tr[1].doc_b)
    assert not real_ids.intersection(all_test_id)
    real_hash=set(tr[1].sha_a)|set(tr[1].sha_b)
    assert not real_hash.intersection(all_test_hash)
    srcs={k:pair_features(neighbourhoods(raw),True) for k,raw in sets.items()}
    assert all(not (set(m.sha_a)|set(m.sha_b)).intersection(set(all_test_hash)|real_hash) for x,m in srcs.values())
    scores={'chance':np.full(len(meta),.5),'raw_word_cosine':tt[:,0]}
    recipes={**{'tstr_'+k:[dat] for k,dat in srcs.items()},'real_four':[tr],
             'source_plus_real_four':[srcs['default42'],tr]}
    params=[]
    for k,domains in recipes.items():
        scaler,clf=fit_model(domains)
        scores[k]=clf.predict_proba(scaler.transform(tt))[:,1]
        params.append({'model':k,'feature':'intercept','coefficient':clf.intercept_[0]})
        for feat,coef,mean,scale in zip(FEATURES,clf.coef_[0],scaler.mean_,scaler.scale_):
            params.append(dict(model=k,feature=feat,coefficient=coef,mean=mean,scale=scale))
    result,delta=evaluate(meta,scores)
    for k,v in scores.items():meta[k]=v
    meta.to_csv(args.output/'official_test_predictions.csv.gz',index=False)
    result.to_csv(args.output/'official_test_results.csv',index=False)
    neighbourhood_scores=[]
    for group, records in meta.groupby('neighbourhood'):
        for model_name in scores:
            neighbourhood_scores.append(dict(model=model_name,neighbourhood=group,parent=records.parent.iat[0],
                pairs=len(records),auc=roc_auc_score(records.same_leaf,records[model_name])))
    pd.DataFrame(neighbourhood_scores).to_csv(args.output/'neighbourhood_auc.csv',index=False)
    delta.to_csv(args.output/'paired_differences.csv',index=False)
    pd.DataFrame(params).to_csv(args.output/'classifier_parameters.csv',index=False)
    real_training=tr[1][['neighbourhood','doc_a','doc_b','sha_a','sha_b','same_leaf']]
    real_training.to_csv(args.output/'real_four_training_pairs.csv.gz',index=False)
    m=dict(synthetic_documents_per_fit=800,synthetic_training_pairs_per_fit=len(srcs['default42'][1]),
           official_train_neighbourhoods=len(train),official_train_unique_documents=len(real_ids),official_train_pairs=len(real_training),
           official_test_unique_documents=len(all_test_id),official_test_pairs=len(meta),official_test_parents=meta.parent.nunique(),
           official_test_neighbourhoods=len(test),feature_names=list(FEATURES),sklearn=sklearn.__version__,numpy=np.__version__)
    (args.output/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
    print(json.dumps(m));print(result.to_string(index=False));print(delta.to_string(index=False))

if __name__=='__main__':
    csv.field_size_limit(20*1024**2)
    with threadpool_limits(limits=1):
        main()
