"""Frozen model-family sensitivity on the SciHTC parent-routing test cohort."""
from pathlib import Path
from argparse import ArgumentParser
import json
import sys
import warnings

import numpy as np
import pandas as pd
import scipy
from scipy.linalg import eigh
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import normalize
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "parent-routing"))
from run_routing import load_text


def get_partitions(official, original, raw_dir):
    manifest = pd.read_csv(official, dtype={"doc_id": str})
    pairs = pd.read_csv(original / "route_pairs.csv")
    rows = manifest[manifest.pair_id.isin(pairs.pair_id)]
    assert rows.doc_id.is_unique and rows.text_sha256.is_unique
    train, test = (load_text(rows[rows.split == s].reset_index(drop=True), raw_dir)
                   for s in ("train", "test"))
    assert (len(train), len(test), train.parent.nunique()) == (3360, 2921, 42)
    assert train.groupby("class_id").size().eq(40).all()
    assert train.groupby("parent").class_id.nunique().eq(2).all()
    return train, test


def cross_grams(train_text, test_text):
    """Average two cosine dot products, each with training-only IDF and vocabulary."""
    train_gram = np.zeros((len(train_text), len(train_text)), dtype=np.float32)
    test_gram = np.zeros((len(test_text), len(train_text)), dtype=np.float32)
    settings = [
        {"analyzer": "word", "ngram_range": (1, 2), "stop_words": "english"},
        {"analyzer": "char_wb", "ngram_range": (3, 5)},
    ]
    for config in settings:
        vect = TfidfVectorizer(dtype=np.float32, sublinear_tf=True, min_df=2, **config)
        train = vect.fit_transform(train_text)
        test = vect.transform(test_text)
        assert np.all(train.getnnz(axis=1)) and np.all(test.getnnz(axis=1))
        for rows, gram in [(train, train_gram), (test, test_gram)]:
            for start in range(0, rows.shape[0], 64):
                select = slice(start, start + 64)
                gram[select] += .5 * (rows[select] @ train.T).toarray()
    assert np.allclose(np.diag(train_gram), 1, atol=3e-5)
    return train_gram, test_gram


def reduced_features(train_gram, test_gram, rank=128):
    """Right singular-vector projections derived from the training Gram matrix."""
    n = len(train_gram)
    values, vectors = eigh(train_gram.astype(np.float64),
                           subset_by_index=(n-rank, n-1), driver="evr")
    assert np.all(values > 0)
    train = vectors * np.sqrt(values)
    test = test_gram @ (vectors / np.sqrt(values))
    return normalize(train), normalize(test)


def neural_model(max_steps, activation):
    return MLPClassifier(hidden_layer_sizes=(64,), activation=activation, solver="lbfgs",
                         alpha=1.0, max_iter=max_steps, max_fun=120000, random_state=4201)


def classify(train, test, training, testing, family, fit_audit, max_steps=8000, activation="tanh"):
    is_kernel = family == "kernel_svm"
    def fit_and_score(tr_indices, labels, test_indices):
        if is_kernel:
            estimator = SVC(C=1, kernel="precomputed")
            xtrain = training[np.ix_(tr_indices, tr_indices)]
            xtest = testing[np.ix_(test_indices, tr_indices)]
        else:
            estimator = neural_model(max_steps, activation)
            xtrain, xtest = training[tr_indices], testing[test_indices]
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always", ConvergenceWarning)
            estimator.fit(xtrain, labels)
        fit_audit.append(dict(model=family, training_count=len(tr_indices),
                              task="parent" if len(tr_indices)==len(train) else train.parent.iloc[tr_indices[0]],
                              iterations=int(np.max(estimator.n_iter_)),
                              fit_warning=" | ".join(str(w.message) for w in seen)))
        return estimator.predict(xtest)

    train_ids = np.arange(len(train))
    test_ids = np.arange(len(test))
    routed = fit_and_score(train_ids, train.parent, test_ids)
    supplied_prediction = np.full(len(test), -1, dtype=np.int64)
    routed_prediction = supplied_prediction.copy()
    actual = test.parent.to_numpy()
    for parent, subgroup in train.groupby("parent"):
        indices = subgroup.index.to_numpy()
        known_parent = actual == parent
        predicted_parent = routed == parent
        joint = np.flatnonzero(known_parent | predicted_parent)
        if not len(joint):
            continue
        choices = fit_and_score(indices, subgroup.class_id, joint)
        supplied_prediction[joint[known_parent[joint]]] = choices[known_parent[joint]]
        routed_prediction[joint[predicted_parent[joint]]] = choices[predicted_parent[joint]]
    assert (supplied_prediction >= 0).all() and (routed_prediction >= 0).all()
    return test[["doc_id", "text_sha256", "parent", "class_id"]].assign(
        model=family, predicted_parent=routed, supplied_parent_leaf=supplied_prediction,
        routed_leaf=routed_prediction)


def baseline(test, original):
    full = pd.read_csv(original / "route_predictions.csv.gz", dtype={"doc_id": str})
    cols = ["doc_id", "text_sha256", "parent", "class_id"]
    cached = {mode: full[(full.split=="test") & (full.route==mode)].set_index("doc_id")
              for mode in ("predicted", "supplied")}
    for records in cached.values():
        assert records.index.is_unique and set(records.index) == set(test.doc_id)
        assert np.array_equal(records.loc[test.doc_id, "text_sha256"], test.text_sha256)
        assert np.array_equal(records.loc[test.doc_id, "class_id"], test.class_id)
        assert np.array_equal(records.loc[test.doc_id, "parent"], test.parent)
    routed = cached["predicted"].loc[test.doc_id]
    supplied = cached["supplied"].loc[test.doc_id]
    return test[cols].assign(model="word_logistic",
        predicted_parent=routed.routed_parent.to_numpy(),
        supplied_parent_leaf=supplied.predicted_leaf.to_numpy(),
        routed_leaf=routed.predicted_leaf.to_numpy())


def summarise(predictions):
    rows = []
    for name, part in predictions.groupby("model", sort=False):
        correct_parent = part.parent == part.predicted_parent
        correct_supplied = part.class_id == part.supplied_parent_leaf
        correct_routed = part.class_id == part.routed_leaf
        assert np.array_equal(correct_routed, correct_parent & correct_supplied)
        rows.append(dict(model=name, n=len(part), parents=part.parent.nunique(),
                         supplied_leaf_count=int(correct_supplied.sum()),
                         correct_parent_count=int(correct_parent.sum()),
                         routed_leaf_count=int(correct_routed.sum()),
                         supplied_leaf_accuracy=correct_supplied.mean(),
                         parent_accuracy=correct_parent.mean(),
                         routed_leaf_accuracy=correct_routed.mean(),
                         routing_gap_pp=100*(correct_supplied.mean()-correct_routed.mean())))
    return pd.DataFrame(rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--scihtc-dir", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=HERE.parent/"threshold-validation/official_partition.csv.gz")
    parser.add_argument("--original", type=Path, default=HERE.parent/"parent-routing")
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--neural-max-steps", type=int, default=8000)
    parser.add_argument("--activation", choices=["tanh","relu"], default="tanh")
    args = parser.parse_args()
    train, test = get_partitions(args.manifest, args.original, args.scihtc_dir)
    output = [baseline(test, args.original)]
    fit_audit = []
    with threadpool_limits(limits=1):
        train_cos, test_cos = cross_grams(train.text, test.text)
        features = reduced_features(train_cos, test_cos)
        # RBF gamma=1 on concatenated, normalised word and character representations.
        # Each component was scaled by 1/sqrt(2), so squared distance is 2*(1-cos).
        for arr in [train_cos, test_cos]:
            np.clip(arr, -1, 1, out=arr)
            np.exp(-2*(1-arr), out=arr)
        print("Fitting kernel SVM", flush=True)
        output.append(classify(train, test, train_cos, test_cos, "kernel_svm", fit_audit))
        print("Fitting neural network", flush=True)
        output.append(classify(train, test, *features, "lsa_mlp", fit_audit, args.neural_max_steps, args.activation))
    predictions = pd.concat(output, ignore_index=True)
    summary = summarise(predictions)
    args.output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output/"predictions.csv.gz", index=False)
    summary.to_csv(args.output/"model_comparison.csv", index=False)
    pd.DataFrame(fit_audit).to_csv(args.output/"fit_audit.csv",index=False)
    versions = dict(numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                    scikit_learn=sklearn.__version__)
    (args.output/"versions.json").write_text(json.dumps(versions, indent=2)+"\n")
    print(summary.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
