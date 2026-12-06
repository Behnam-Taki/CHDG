"""Evaluate the effect of predicting the parent on official SciHTC documents."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

def model():
    return make_pipeline(TfidfVectorizer(min_df=2,stop_words="english",sublinear_tf=True),
                         LogisticRegression(C=10,max_iter=1000))

def load_text(rows, base):
    lookup=dict(zip(rows.source_record_index0,rows.doc_id))
    texts={}
    split=rows.split.iloc[0]
    with (base/f"{split}_title_abstract_keywords.csv").open(encoding="utf-8-sig",errors="surrogateescape",newline="") as f:
        for i, record in enumerate(csv.DictReader(f)):
            if i in lookup:
                doc=lookup[i]; assert doc==record['id'].strip()
                texts[doc]=record['Abstract'].strip()
    data=rows.copy()
    data['text']=data.doc_id.map(texts)
    assert data.text.notna().all()
    hashes=data.text.map(lambda s:sha256(s.encode()).hexdigest())
    assert hashes.tolist()==data.text_sha256.tolist()
    return data

def local_predictions(rows, parents, classifiers):
    output=rows[['doc_id','text_sha256','class_id','parent']].copy()
    output['routed_parent']=parents
    leaf=np.empty(len(rows),dtype=int)
    confidence=np.empty(len(rows))
    for parent in np.unique(parents):
        ids=np.flatnonzero(parents==parent)
        cl=classifiers[parent]
        scores=cl.predict_proba(rows.text.iloc[ids])
        leaf[ids]=cl.classes_[np.argmax(scores,axis=1)]
        confidence[ids]=scores.max(axis=1)
    output['predicted_leaf']=leaf
    output['confidence']=confidence
    output['parent_correct']=output.parent==output.routed_parent
    output['leaf_correct']=output.class_id==leaf
    assert not ((~output.parent_correct)&output.leaf_correct).any()
    return output

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--scihtc-dir',type=Path,required=True)
    parser.add_argument('--source-threshold',type=float,default=0.5473186287708581)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    m=pd.read_csv(args.manifest,dtype={'doc_id':str})
    assert m.doc_id.is_unique and m.text_sha256.is_unique
    # Choose one complete pair per parent by the original numeric class identifiers.
    pairs=m[m.split=='train'].groupby(['parent','pair_id']).class_id.apply(lambda a:tuple(sorted(a.unique()))).reset_index(name='classes')
    assert all(len(x)==2 for x in pairs.classes)
    plan=pairs.sort_values(['parent','classes']).drop_duplicates('parent').copy()
    assert len(plan)==42
    use=m[m.pair_id.isin(plan.pair_id)]
    data={s:load_text(use[use.split==s].reset_index(drop=True),args.scihtc_dir) for s in ('train','dev','test')}
    tr=data['train']; assert len(tr)==3360 and tr.groupby('class_id').size().eq(40).all()
    warnings.simplefilter('error',ConvergenceWarning)
    with threadpool_limits(limits=1):
        gate=model().fit(tr.text,tr.parent)
        locals_={k:model().fit(g.text,g.class_id) for k,g in tr.groupby('parent')}
        scores=[]
        for split in ('dev','test'):
            rows=data[split]
            for mode,routed in [('supplied',rows.parent.to_numpy()),('predicted',gate.predict(rows.text))]:
                output=local_predictions(rows,routed,locals_)
                scores.append(output.assign(split=split,route=mode))
    oof=pd.concat(scores,ignore_index=True)
    results=[]
    for mode,g in oof.groupby('route'):
        test=g[g.split=='test'];dev=g[g.split=='dev']
        for policy,tau in [('always',0),('source',args.source_threshold),('local',np.quantile(dev.confidence,.25,method='linear'))]:
            accept=test.confidence>=tau
            bad=~test.leaf_correct
            results.append(dict(route=mode,policy=policy,threshold=tau,n=len(test),accepted=int(accept.sum()),
                deferred=int((~accept).sum()),parent_correct=int(test.parent_correct.sum()),leaf_correct=int(test.leaf_correct.sum()),
                wrong_automatic=int((accept&bad).sum()),wrong_parent_automatic=int((accept&~test.parent_correct).sum()),
                wrong_parent_deferred=int((~accept&~test.parent_correct).sum()),parent_accuracy=test.parent_correct.mean(),
                forced_accuracy=test.leaf_correct.mean(),coverage=accept.mean(),accepted_accuracy=test.loc[accept,'leaf_correct'].mean(),
                wrong_automatic_per_100=100*(accept&bad).mean()))
    args.output.mkdir(parents=True,exist_ok=True)
    plan.to_csv(args.output/'route_pairs.csv',index=False)
    oof.to_csv(args.output/'route_predictions.csv.gz',index=False)
    pd.DataFrame(results).to_csv(args.output/'route_summary.csv',index=False)
    print({s:len(df) for s,df in data.items()})
    print(pd.DataFrame(results)[['route','policy','parent_accuracy','forced_accuracy','coverage','accepted_accuracy','wrong_automatic_per_100','wrong_parent_deferred']].to_string(index=False))
if __name__=='__main__':main()
