"""Use upstream uncertainty at the same pre-specified batch review workload."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from run_sensitivity import HERE, get_partitions
from run_routing import model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scihtc-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=HERE.parent/"threshold-validation/official_partition.csv.gz")
    parser.add_argument("--original", type=Path, default=HERE.parent/"parent-routing")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    train, test = get_partitions(args.manifest, args.original, args.scihtc_dir)
    cache = pd.read_csv(args.original/"route_predictions.csv.gz",dtype={"doc_id":str},
                        float_precision="round_trip").query("split=='test' and route=='predicted'").set_index("doc_id")
    known = cache.loc[test.doc_id]
    assert len(known)==len(test)==cache.index.nunique()
    assert np.array_equal(known.text_sha256,test.text_sha256)
    with threadpool_limits(limits=1):
        gate = model().fit(train.text,train.parent)
        parent_proba = gate.predict_proba(test.text)
    assert np.array_equal(known.routed_parent,gate.classes_[parent_proba.argmax(axis=1)])
    scores = known[["text_sha256","parent","class_id","predicted_leaf","routed_parent","confidence"]].reset_index().rename(columns={"confidence":"child_score"})
    scores["parent_score"] = parent_proba.max(axis=1)
    scores["product_score"] = scores.parent_score*scores.child_score
    n = len(scores)
    k = round(n*.75)
    assert k == 2191
    scores["parent_wrong"]=scores.parent.ne(scores.routed_parent)
    scores["leaf_wrong"]=scores.class_id.ne(scores.predicted_leaf)
    results=[]
    for rule in ["child","parent","product"]:
        col=rule+"_score"
        ranked=scores.sort_values([col,"doc_id"],ascending=[False,True])
        # Paper ID breaks any ties without looking at labels.
        accept=scores.index.isin(ranked.index[:k])
        scores[rule+"_accept"]=accept
        e=(accept & scores.leaf_wrong).sum()
        results.append(dict(rule=rule,n=n,accepted=int(accept.sum()),reviews=n-k,
                            wrong_automatic=int(e), wrong_per_100=100*e/n,
                            accepted_accuracy=1-e/k,
                            wrong_parent_automatic=int((accept & scores.parent_wrong).sum()),
                            wrong_parent_referred=int((~accept & scores.parent_wrong).sum())))
    parents=sorted(scores.parent.unique())
    freqs=np.random.default_rng(9871).multinomial(len(parents),[1/len(parents)]*len(parents),size=10000)
    for d in results:
        delta=(scores[d["rule"]+"_accept"].astype(int)-scores.child_accept.astype(int))*scores.leaf_wrong
        gs=delta.groupby(scores.parent).agg(["sum","count"]).loc[parents]
        values=100*(freqs@gs["sum"].to_numpy())/(freqs@gs["count"].to_numpy())
        d["difference_from_child_per_100"]=100*delta.mean()
        d["difference_lo"],d["difference_hi"]=np.quantile(values,[.025,.975])
    summary=pd.DataFrame(results)
    args.output.mkdir(parents=True,exist_ok=True)
    scores.to_csv(args.output/"joint_review_predictions.csv.gz",index=False)
    summary.to_csv(args.output/"joint_review_summary.csv",index=False)
    print(summary.to_string(index=False))


if __name__=="__main__":
    main()
