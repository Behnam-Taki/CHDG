"""Secondary source-domain diagnostic with all test documents disjoint from fitting within each fold."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from threadpoolctl import threadpool_limits

from run_kinship import RUNS, HERE, source_records, neighbourhoods, pair_features, fit_model


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for k in RUNS: cli.add_argument('--'+k,required=True,type=Path)
    cli.add_argument('--output',type=Path,default=HERE)
    args=cli.parse_args()
    all_runs=[]
    for name,tree in RUNS.items():
        raw=source_records(getattr(args,name),tree)
        folds=[]
        for k in range(5):
            train={c:v[:10*k]+v[10*(k+1):] for c,v in raw.items()}
            test={c:v[10*k:10*k+8] for c,v in raw.items()}
            train_data=pair_features(neighbourhoods(train),True)
            x,df=pair_features(neighbourhoods(test),False)
            train_hashes=set(train_data[1].sha_a) | set(train_data[1].sha_b)
            assert train_hashes.isdisjoint(set(df.sha_a)|set(df.sha_b))
            scaler,model=fit_model([train_data])
            df['confidence']=model.predict_proba(scaler.transform(x))[:,1]
            df['raw_word_cosine']=x[:,0]
            df['fold']=k
            folds.append(df)
        result=pd.concat(folds,ignore_index=True)
        assert len(result)==320 and len(set(result.sha_a)|set(result.sha_b))==640
        result['run']=name
        all_runs.append(result)
    data=pd.concat(all_runs,ignore_index=True)
    data.to_csv(args.output/'source_validation_predictions.csv.gz',index=False)
    stats=[]
    for key,g in data.groupby('run',sort=False):
        stats.append(dict(run=key,unique_documents=2*len(g),pairs=len(g),auc=roc_auc_score(g.same_leaf,g.confidence),
                          balanced_accuracy=balanced_accuracy_score(g.same_leaf,g.confidence>=.5),
                          raw_word_cosine_auc=roc_auc_score(g.same_leaf,g.raw_word_cosine)))
    table=pd.DataFrame(stats)
    print(table.to_string(index=False))
    table.to_csv(args.output/'source_validation.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
