"""Fit within-corpus sibling classifiers, then transfer a CHDG-calibrated deferral threshold."""
import argparse
import csv
import hashlib
import json
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).resolve().parent
TREE_IDS = {'default42': '73756e66c6783006', 'default43': '606a95f376c57634', 'cfgA': 'c73f87b07f812ba0'}
TARGET_COVERAGES = (0.75, 0.60, 0.90)


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def synthetic_groups(source, expected_tree):
    rows = [json.loads(line) for line in source.read_text(encoding='utf-8').splitlines() if line.strip()]
    assert len(rows) == len({r['key'] for r in rows}) == len({r['text'].strip() for r in rows}) == 800
    assert {r['tree_id'] for r in rows} == {expected_tree}
    leaves = sorted({r['node_id'] for r in rows})
    assert len(leaves) == 16
    groups = {}
    for class_id, leaf in enumerate(leaves):
        members = sorted((r for r in rows if r['node_id'] == leaf), key=lambda r: r['key'])
        assert len(members) == 50
        groups[class_id] = [(r['key'], r['text'].strip(), digest(r['text'].strip())) for r in members]
    return groups


def scihtc_groups(source, design):
    chosen = pd.read_csv(design / 'scihtc_records.csv.gz', dtype={'id': str})
    lookup = {r.source_record_index0: r for r in chosen.itertuples()}
    assert len(lookup) == len(chosen) == 5350
    texts = {}
    with source.open(encoding='utf-8-sig', errors='surrogateescape', newline='') as stream:
        for index, record in enumerate(csv.DictReader(stream)):
            if index in lookup:
                ref = lookup[index]
                text = record['Abstract'].strip()
                assert record['id'].strip() == ref.id and digest(text) == ref.text_sha256
                texts[ref.id] = text
    assert len(texts) == len(chosen)
    return {c: [(r.id, texts[r.id], r.text_sha256) for r in g.sort_values('within_class_position').itertuples()]
            for c, g in chosen.groupby('class_id')}


def predict_task(corpus, definition, groups, reference):
    class_a, class_b = definition['class_a'], definition['class_b']
    records = groups[class_a] + groups[class_b]
    assert len(records) == len({r[2] for r in records}) == 100
    texts = [r[1] for r in records]
    labels = np.repeat([0, 1], 50)
    folds = StratifiedKFold(5, shuffle=True, random_state=definition['fold_seed'])
    rows = []
    for number, (train, test) in enumerate(folds.split(texts, labels), start=1):
        if 'test_positions_by_fold' in definition:
            assert test.tolist() == definition['test_positions_by_fold'][number-1]
        classifier = make_pipeline(TfidfVectorizer(sublinear_tf=True, stop_words='english', min_df=2),
                                   LogisticRegression(C=10, max_iter=1000))
        classifier.fit([texts[i] for i in train], labels[train])
        decisions = classifier.predict([texts[i] for i in test]).astype(int)
        probabilities = classifier.predict_proba([texts[i] for i in test])
        assert np.array_equal(decisions, probabilities.argmax(axis=1))
        assert abs((decisions == labels[test]).mean() - reference[f'fold_{number}_accuracy']) < 1e-12
        for pos, pred, prob in zip(test, decisions, probabilities):
            doc_id, _, sha = records[pos]
            rows.append((corpus, definition['pair_id'], class_a, class_b, int(pos), number, doc_id, sha,
                         (class_a,class_b)[labels[pos]], (class_a,class_b)[pred], float(prob[1]),
                         float(prob[pred]), int(pred == labels[pos])))
    assert len(rows) == len({r[4] for r in rows}) == 100
    return rows


def summarise(scores, threshold, target):
    summaries, pairs = [], []
    for corpus, data in scores.groupby('corpus', sort=False):
        pairs_here = []
        for pair_id, p in data.groupby('pair_id'):
            retained = p.confidence >= threshold
            wrong = int((p.correct == 0).sum())
            n = len(p)
            automatic = int(retained.sum())
            residual = int(((p.correct == 0) & retained).sum())
            expected = wrong * automatic / n
            pairs_here.append(dict(corpus=corpus, pair_id=pair_id, target_coverage=target, threshold=threshold,
                                   n=n, errors=wrong, automatic=automatic, referred=n-automatic,
                                   residual_errors=residual, expected_random_errors=expected,
                                   gain_vs_random=expected-residual))
        pairs.extend(pairs_here)
        q = pd.DataFrame(pairs_here)
        n, error, n_auto = int(q.n.sum()), int(q.errors.sum()), int(q.automatic.sum())
        residual, random = int(q.residual_errors.sum()), float(q.expected_random_errors.sum())
        assert n_auto > 0
        summaries.append(dict(corpus=corpus, target_coverage=target, threshold=threshold, tasks=len(q),
                              n=n, unique_documents=data.doc_id.nunique(), unique_leaves=data.true_class.nunique(),
                              coverage=n_auto/n, automatic=n_auto, referred=n-n_auto,
                              unconditional_accuracy=1-error/n, unconditional_errors=error,
                              accuracy_among_automatic=1-residual/n_auto,
                              residual_errors=residual, residual_errors_per_100=100*residual/n,
                              random_residual_errors=random, random_residual_per_100=100*random/n,
                              gain_vs_random_per_100=100*(random-residual)/n,
                              pairs_better=int((q.gain_vs_random > 1e-9).sum()),
                              pairs_tied=int((q.gain_vs_random.abs() <= 1e-9).sum()),
                              pairs_worse=int((q.gain_vs_random < -1e-9).sum())))
    return summaries, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in TREE_IDS:
        parser.add_argument('--'+key, type=Path, required=True, help='Corresponding retained texts.jsonl')
    parser.add_argument('--scihtc-train', type=Path, required=True,
                        help='Original SciHTC train_title_abstract_keywords.csv (UTF-8, with original row order)')
    parser.add_argument('--design', type=Path, default=HERE/'design')
    parser.add_argument('--output', type=Path, default=HERE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plan = json.loads((args.design/'tasks.json').read_text())
    ref = pd.read_csv(args.design/'reference_fold_scores.csv').set_index(['corpus','pair_id'])
    assert len(ref) == 121 and not ref.index.duplicated().any()
    rows = []
    warnings.simplefilter('error', ConvergenceWarning)
    for corpus in [*TREE_IDS, 'scihtc']:
        real = corpus == 'scihtc'
        groups = scihtc_groups(args.scihtc_train, args.design) if real else synthetic_groups(getattr(args,corpus), TREE_IDS[corpus])
        for definition in plan['scihtc' if real else 'synthetic']:
            scores = ref.loc[(corpus,definition['pair_id'])]
            rows.extend(predict_task(corpus, definition, groups, scores))
        print('Checked five-fold held-out accuracy for every sibling task in', corpus, flush=True)
    scores = pd.DataFrame(rows, columns=['corpus','pair_id','class_a','class_b','task_position','fold',
                                         'doc_id','text_sha256','true_class','predicted_class','p_class_b','confidence','correct'])
    assert len(scores) == 12100
    assert scores.drop_duplicates(['corpus','text_sha256']).text_sha256.is_unique
    summaries, pairs = [], []
    for target in TARGET_COVERAGES:
        threshold = float(np.quantile(scores.loc[scores.corpus=='default42','confidence'], 1-target, method='linear'))
        sub, per = summarise(scores, threshold, target)
        summaries.extend(sub)
        pairs.extend(per)
        if target == .75:
            scores['auto_at_primary_threshold'] = scores.confidence >= threshold
    compression = {'method':'gzip','mtime':0}
    scores.to_csv(args.output/'policy_predictions.csv.gz',index=False,compression=compression)
    pd.DataFrame(pairs).to_csv(args.output/'policy_per_pair.csv',index=False)
    df = pd.DataFrame(summaries)
    df.to_csv(args.output/'policy_summary.csv',index=False)
    (args.output/'validation.json').write_text(json.dumps(dict(folds_matched=len(ref)*5, pair_tasks=len(ref),
          item_predictions=len(scores), scipy_note='No inferential tests.', sklearn=sklearn.__version__, numpy=np.__version__,
          pandas=pd.__version__, targets=list(TARGET_COVERAGES), source='default42', tie_rule='accept confidence >= threshold',
          calibration='np.quantile(scores, 1 - target, method="linear")', quality='All per-fold scores agree within 1e-12; no convergence warnings.'),indent=2)+'\n')
    print(df.to_string(index=False),flush=True)


if __name__ == '__main__':
    main()
