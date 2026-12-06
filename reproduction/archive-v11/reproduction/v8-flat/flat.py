"""Compare direct and routed leaf prediction on the frozen official SciHTC cohort."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
REP = HERE.parent
sys.path.insert(0, str(REP/"routing-sensitivity"))
from run_sensitivity import cross_grams, get_partitions, neural_model, reduced_features
from run_routing import model as word_model


def compare(name, flat, results, test, training_index, boot_counts):
    routed = results.loc[results.model == name].set_index('doc_id')
    assert routed.index.is_unique and set(routed.index) == set(test.doc_id)
    observed = routed.loc[test.doc_id].reset_index()
    for col in ['doc_id','text_sha256','parent','class_id']:
        assert np.array_equal(test[col].to_numpy(), observed[col].to_numpy())
    assert set(flat).issubset(training_index)
    frame = observed.assign(flat_leaf=flat)
    truth = frame.class_id
    frame['flat_correct'] = truth.eq(frame.flat_leaf)
    frame['routed_correct'] = truth.eq(frame.routed_leaf)
    parents = frame.groupby('parent', sort=True).agg(
        n=('doc_id','size'), flat=('flat_correct','sum'), routed=('routed_correct','sum'))
    assert len(parents) == 42
    delta = parents.flat - parents.routed
    bs = 100 * (boot_counts @ delta.to_numpy()) / (boot_counts @ parents.n.to_numpy())
    low,high = np.quantile(bs, [.025,.975])
    result = dict(model=name,n=len(frame),flat_correct=int(parents.flat.sum()),
                  routed_correct=int(parents.routed.sum()),flat_accuracy=100*frame.flat_correct.mean(),
                  routed_accuracy=100*frame.routed_correct.mean(),difference_pp=100*delta.sum()/len(frame),
                  lower_pp=low, upper_pp=high)
    return frame,result


def run(raw_dir):
    train,test = get_partitions(REP/'threshold-validation/official_partition.csv.gz',
                                REP/'parent-routing',raw_dir)
    assert train.class_id.nunique() == 84
    assert not set(train.doc_id) & set(test.doc_id)
    assert not set(train.text_sha256) & set(test.text_sha256)
    original = pd.read_csv(REP/'routing-sensitivity/predictions.csv.gz',dtype={'doc_id':str})
    models={}
    audit=[]
    def predict(family,model,xtrain,xtest):
        print("Fitting",family,flush=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',ConvergenceWarning)
            model.fit(xtrain,train.class_id)
        assert np.array_equal(model.classes_,np.sort(train.class_id.unique()))
        fitted = model.steps[-1][1] if hasattr(model,'steps') else model
        audit.append(dict(model=family, iterations=int(np.max(fitted.n_iter_)),
                          warnings='|'.join(str(w.message) for w in caught)))
        models[family]=model.predict(xtest)
    with threadpool_limits(limits=1):
        predict('word_logistic',word_model(),train.text,test.text)
        print("Computing word/character Gram matrices",flush=True)
        train_gram,test_gram=cross_grams(train.text,test.text)
        inputs,outputs=reduced_features(train_gram,test_gram)
        for gram in (train_gram,test_gram):
            np.clip(gram,-1,1,out=gram)
            np.exp(-2*(1-gram),out=gram)
        predict('kernel_svm',SVC(C=1,kernel='precomputed'),train_gram,test_gram)
        predict('lsa_mlp',neural_model(8000,'tanh'),inputs,outputs)
    boot_counts=np.random.default_rng(45100).multinomial(42,np.full(42,1/42),size=10000)
    rows,summaries=[],[]
    for name,pred in models.items():
        sampled,summary=compare(name,pred,original,test,set(train.class_id),boot_counts)
        rows.append(sampled); summaries.append(summary)
    out=pd.DataFrame(summaries)
    print(out.to_string(index=False))
    assert all(s['routed_correct']==v for s,v in zip(summaries,[1024,1100,861]))
    pd.concat(rows).to_csv(HERE/'flat_predictions.csv.gz',index=False)
    out.to_csv(HERE/'flat_summary.csv',index=False)
    pd.DataFrame(audit).to_csv(HERE/'fit_audit.csv',index=False)
    print(audit,flush=True)

if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--scihtc-dir',type=Path,required=True)
    run(parser.parse_args().scihtc_dir)
