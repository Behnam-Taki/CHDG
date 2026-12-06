"""Compare source, target-development and test-budget thresholds on official SciHTC splits."""
import argparse
import csv
import hashlib
import json
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

COVERAGE = 0.75
SOURCE_THRESHOLD = 0.5473186287708581
BOOTSTRAP_SEED = 318005
BOOTSTRAPS = 10000


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def partition(source, design, disjoint_pairs, out):
    tasks = json.loads((design/'tasks.json').read_text())['scihtc']
    selected = set(pd.read_csv(disjoint_pairs).pair_id)
    tasks = [t for t in tasks if t['pair_id'] in selected]
    classes = {}
    for t in tasks:
        for side in ['a','b']:
            c = t['class_'+side]
            path = json.loads(t['path_'+side])
            assert c not in classes
            classes[c] = (t['pair_id'],json.dumps(path, separators=(',',':')),
                          json.dumps(path[:-1], separators=(',',':')))
    assert len(classes)==94 and len(tasks)==47
    label_lookup = {tuple(json.loads(full)): c for c, (_,full,parent) in classes.items()}
    chosen=pd.read_csv(design/'scihtc_records.csv.gz',dtype={'id':str})
    chosen=chosen[chosen.class_id.isin(classes)]
    by_index={}
    for t in tasks:
        fold1_test = set(t['test_positions_by_fold'][0])
        twoclasses = (t['class_a'],t['class_b'])
        for pos,c in enumerate(twoclasses):
            rows=chosen[chosen.class_id==c].sort_values('within_class_position')
            assert len(rows)==50
            for offs,r in enumerate(rows.itertuples()):
                if pos*50+offs not in fold1_test:
                    by_index[r.source_record_index0]=r
    assert len(by_index)==3760

    meta=[]
    texts={}
    audits={}
    earlier_ids=set()
    earlier_hashes=set()
    for split in ['train','dev','test']:
        labels={}
        if split!='train':
            with (source/(split+'_ids_all_categories.csv')).open(encoding='utf-8-sig',newline='') as f:
                for r in csv.DictReader(f):
                    leaf=tuple(s.strip() for s in r['Category'].split('->'))
                    assert leaf[0]=='CCS'
                    if len(leaf)>=5 and not any('~' in z for z in leaf):
                        labels[r['id'].strip()]=label_lookup.get(leaf[1:5])
        ids=set()
        hashes=set()
        labels_by_hash=defaultdict(set)
        pending=[]
        counters=Counter()
        with (source/(split+'_title_abstract_keywords.csv')).open(encoding='utf-8-sig',errors='surrogateescape',newline='') as f:
            for index,row in enumerate(csv.DictReader(f)):
                ident=row['id'].strip()
                assert ident not in ids
                ids.add(ident)
                txt=row['Abstract'].strip()
                if not txt:continue
                try:sh=digest(txt)
                except UnicodeEncodeError:continue
                hashes.add(sh)
                if split=='train':
                    if index not in by_index:continue
                    old=by_index[index]
                    assert old.id==ident and old.text_sha256==sh
                    c=old.class_id
                else:
                    c=labels.get(ident)
                    labels_by_hash[sh].add(c)
                    if c is None:continue
                counters['eligible_valid_rows']+=1
                if ident in earlier_ids or sh in earlier_hashes:
                    counters['earlier_split_overlap']+=1
                    continue
                pending.append((index,ident,sh,c,txt))
        seen=set()
        for index,ident,sh,c,txt in pending:
            if len(labels_by_hash.get(sh, ()))>1:
                counters['conflicting_projected_label']+=1
                continue
            if sh in seen:
                counters['same_split_duplicates']+=1
                continue
            seen.add(sh)
            pair,full,parent=classes[c]
            meta.append((split,ident,sh,c,pair,full,parent,index))
            assert ident not in texts
            texts[ident]=txt
        counters['retained']=len(seen)
        audits[split]=dict(counters)
        earlier_ids.update(ids)
        earlier_hashes.update(hashes)

    m=pd.DataFrame(meta,columns=['split','doc_id','text_sha256','class_id','pair_id','class_path','parent','source_record_index0'])
    assert len(m)==m.text_sha256.nunique()==m.doc_id.nunique()
    assert m.groupby('split').class_id.nunique().eq(94).all()
    assert m[m.split.eq('train')].groupby('class_id').size().eq(40).all()
    m.to_csv(out/'official_partition.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    (out/'partition_audit.json').write_text(json.dumps(audits,indent=2)+'\n')
    return m,texts,tasks


def heldout_probs(m,texts,tasks):
    results=[]
    for t in tasks:
        items=m[m.pair_id==t['pair_id']]
        train=items[items.split=='train']
        valtest=items[items.split!='train']
        model=make_pipeline(TfidfVectorizer(sublinear_tf=True, stop_words='english', min_df=2),
                            LogisticRegression(C=10,max_iter=1000))
        model.fit([texts[i] for i in train.doc_id],train.class_id)
        proba=model.predict_proba([texts[i] for i in valtest.doc_id])
        classes=model.classes_
        assert list(classes)==[t['class_a'],t['class_b']]
        pred=classes[proba.argmax(1)]
        x=valtest[['split','doc_id','text_sha256','class_id','pair_id','parent']].copy()
        x['p_class_b']=proba[:,1]
        x['class_b']=t['class_b']
        x['prediction']=pred
        x['confidence']=proba.max(1)
        x['correct']=pred==valtest.class_id.values
        results.append(x)
    return pd.concat(results,ignore_index=True)


def metrics(frame,threshold):
    z=frame.assign(accepted=frame.confidence.ge(threshold),wrong=~frame.correct)
    z['auto_wrong']=z.accepted & z.wrong
    pairs=z.groupby('pair_id').agg(n=('doc_id','size'),accepted=('accepted','sum'),wrong=('wrong','sum'),
                                  auto_wrong=('auto_wrong','sum'),parent=('parent','first'))
    pairs['random_expected']=pairs.accepted*pairs.wrong/pairs.n
    n,accepted,errors,auto_wrong,expected=pairs[['n','accepted','wrong','auto_wrong','random_expected']].sum()
    return {'n':int(n),'accepted':int(accepted),'referrals':int(n-accepted),'auto_wrong':int(auto_wrong),
            'forced_accuracy':1-errors/n,'coverage':accepted/n,'gap_pp':100*(accepted/n-COVERAGE),
            'accepted_accuracy':1-auto_wrong/accepted,'auto_wrong_per100':100*auto_wrong/n,
            'matched_random_wrong_per100':100*expected/n,'better_worse_tie':[int((pairs.auto_wrong < pairs.random_expected-1e-9).sum()),
            int((pairs.auto_wrong > pairs.random_expected+1e-9).sum()),int(((pairs.auto_wrong-pairs.random_expected).abs()<=1e-9).sum())]},pairs


def reliability(frame):
    p=frame.p_class_b.values
    y=(frame.class_id==frame.class_b).values.astype(float)
    k=np.digitize(p,np.arange(1,10)/10)
    bin_rows=[]
    for v in sorted(set(k)):
        mask=k==v
        bin_rows.append((int(v),int(mask.sum()),p[mask].mean(), y[mask].mean()))
    ece=sum(n*abs(a-b) for _,n,a,b in bin_rows)/len(y)
    return float(np.mean((p-y)**2)),float(ece),bin_rows


def cluster_bootstrap(per_pair,out):
    rows=[]
    vals={}
    parent_names=sorted(per_pair.parent.unique())
    rng=np.random.default_rng(BOOTSTRAP_SEED)
    draws=rng.multinomial(len(parent_names),np.repeat(1/len(parent_names),len(parent_names)),size=BOOTSTRAPS)
    for name,df in per_pair.groupby('method'):
        byp=df.groupby('parent')[['n','accepted','auto_wrong']].sum().reindex(parent_names)
        rep=draws@byp.values
        vals[name]=np.column_stack([100*rep[:,1]/rep[:,0],100*(1-rep[:,2]/rep[:,1]),100*rep[:,2]/rep[:,0]])
    diff=vals['target_dev']-vals['source42']
    for i,m in enumerate(['coverage_pp','accepted_accuracy_pp','auto_wrong_per100']):
        lo,hi=np.quantile(diff[:,i],[.025,.975]); rows.append((m,lo,hi))
    pd.DataFrame(rows,columns=['target_dev_minus_source42','lo_95','hi_95']).to_csv(out/'paired_parent_bootstrap.csv',index=False)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--scihtc',type=Path,required=True,help='Official extracted SciHTC directory, train/dev/test CSVs')
    a.add_argument('--design',type=Path,required=True,help='V2 decision-rule/design with tasks and selected records')
    a.add_argument('--pairs',type=Path,required=True,help='The frozen 47-pair subset CSV from experiment 6')
    a.add_argument('--out',type=Path,required=True)
    args=a.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True)
    warnings.simplefilter('error',ConvergenceWarning)
    m,texts,tasks=partition(args.scihtc,args.design,args.pairs,out)
    print('partition ready:',m.groupby('split').size().to_dict(),flush=True)
    with threadpool_limits(limits=1):scores=heldout_probs(m,texts,tasks)
    dev=scores[scores.split=='dev'];test=scores[scores.split=='test']
    thresholds={'source42':SOURCE_THRESHOLD,'target_dev':np.quantile(dev.confidence,1-COVERAGE,method='linear'),
                'test_budget_oracle':np.quantile(test.confidence,1-COVERAGE,method='linear')}
    summary=[];perpair=[]
    for method,t in thresholds.items():
        row,pairs=metrics(test,t)
        summary.append({'method':method,'threshold':t,**row})
        perpair.append(pairs.reset_index().assign(method=method))
    df=pd.DataFrame(summary)
    pieces=pd.concat(perpair,ignore_index=True)
    df.to_csv(out/'official_thresholds.csv',index=False)
    pieces.to_csv(out/'official_pair_outcomes.csv',index=False)
    scores.to_csv(out/'official_predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    cluster_bootstrap(pieces,out)
    rel=[];bins=[]
    for name,v in [('dev',dev),('test',test)]:
        bs,ece,b= reliability(v)
        rel.append((name,len(v),v.confidence.mean(),v.correct.mean(),bs,ece))
        bins.extend([(name,*t) for t in b])
    pd.DataFrame(rel,columns=['split','n','mean_max_probability','forced_accuracy','binary_brier','ece_10_equal_width_binary']).to_csv(out/'reliability.csv',index=False)
    pd.DataFrame(bins,columns=['split','decile_index','n','mean_p_class_b','actual_class_b_fraction']).to_csv(out/'reliability_bins.csv',index=False)
    (out/'versions.json').write_text(json.dumps({'numpy':np.__version__,'pandas':pd.__version__,'scikit_learn':sklearn.__version__,'bootstrap_replicates':BOOTSTRAPS,'bootstrap_seed':BOOTSTRAP_SEED},indent=2)+'\n')
    print(df.to_string(index=False))

if __name__=='__main__':main()
