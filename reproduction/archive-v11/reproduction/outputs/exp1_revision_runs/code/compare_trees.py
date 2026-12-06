"""Balanced exhaustive external-test classification; see ../protocol.json."""
import argparse
import ast
from collections import Counter
from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Tuple
import warnings

if os.environ.get('PYTHONHASHSEED') != '0':
    raise RuntimeError('Launch with PYTHONHASHSEED=0')
for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'LOKY_MAX_CPU_COUNT']:
    os.environ[name] = '1'

import numpy as np
import scipy
from scipy.sparse import csr_matrix
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_score
from model import SyntheticGeneratorModel
from pilot_repair import AUDIT, install

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / 'protocol.json').read_text())
START = time.monotonic()
labels = np.repeat([0, 1], 80)
test_labels = np.repeat([0, 1], 20)


def load_original_evaluator():
    path = ROOT / 'code/evaluator_original.py'
    nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef)
             and n.name in ('LanguageAgnosticFeatureExtractor', 'MachineLearningPerfomer')]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), globals())


def save_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def log(msg):
    print(f'{time.monotonic() - START:.1f}s {msg}', flush=True)


def get_tree(config, seed):
    random.seed(seed)
    np.random.seed(seed)
    initial, decay = PROTOCOL['settings'][str(config)]
    with redirect_stdout(io.StringIO()):
        tree = SyntheticGeneratorModel(['noun', 'adj', 'adv', 'verb'], 2)
        tree.derivate(max_derivation_level=4, branching_factor=2,
                      initial_distance_scale=initial, decay_factor=decay)
    return tree


def height(a, b):
    return (a ^ b).bit_length()


class Collection:
    """Sufficient statistics for recomputing the original pair-specific features."""
    def __init__(self, texts, extractor):
        self.texts = texts
        self.train_hashes = {digest(t) for t in texts[:80]}
        self.test_hashes = {digest(t) for t in texts[80:]}
        self.hash = digest(''.join(digest(t) for t in texts))
        self.characters = set(''.join(texts[:80]))
        self.char_order = sorted(set(''.join(texts)))
        self.char_indices = dict(zip(self.char_order, range(len(self.char_order))))
        self.char_freqs = np.zeros((len(texts), len(self.char_order)))
        self.stats = np.stack([extractor._compute_statistical_features(t) for t in texts])
        self.ngram_totals = Counter()
        vocab = {}
        col_list = []
        counts = []
        ptr = [0]
        for i, t in enumerate(texts):
            char_counts = Counter(t)
            for c, freq in char_counts.items():
                self.char_freqs[i, self.char_indices[c]] = freq / len(t)
            grams = extractor._extract_ngrams(t)
            if i < 80:
                self.ngram_totals.update(grams)
            denominator = sum(grams.values()) or 1
            for gram, count in grams.items():
                if gram not in vocab:
                    vocab[gram] = len(vocab)
                col_list.append(vocab[gram])
                counts.append(count / denominator)
            ptr.append(len(counts))
        self.vocab = vocab
        self.grams = csr_matrix((counts, col_list, ptr), shape=(len(texts), len(vocab)))

    def features(self, chars, grams):
        char = np.zeros((len(self.texts), len(chars)))
        for j, c in enumerate(chars):
            if c in self.char_indices:
                char[:, j] = self.char_freqs[:, self.char_indices[c]]
        found = [(j, self.vocab[g]) for j, g in enumerate(grams) if g in self.vocab]
        ng = np.zeros((len(self.texts), len(grams)))
        if found:
            new_index, local = zip(*found)
            ng[:, new_index] = self.grams[:, local].toarray()
        return np.column_stack((char, ng, self.stats))


def pair_eval(a, b, validate):
    cnt = a.ngram_totals.copy()
    cnt.update(b.ngram_totals)
    grams = [gram for gram, count in cnt.most_common(800)]
    chars = sorted(a.characters | b.characters)
    xa, xb = a.features(chars, grams), b.features(chars, grams)
    train = np.concatenate((xa[:80], xb[:80]))
    test = np.concatenate((xa[80:], xb[80:]))
    model = LogisticRegression(random_state=42, max_iter=1000, solver='liblinear')
    model.fit(train, labels)
    pred = model.predict(test)
    acc = float(np.mean(pred == test_labels))
    ll = float(log_loss(test_labels, model.predict_proba(test)))
    if validate:
        xtr = a.texts[:80] + b.texts[:80]
        xte = a.texts[80:] + b.texts[80:]
        ref = LanguageAgnosticFeatureExtractor(ngram_range=(2, 4), max_ngrams=800,
                                               use_char_features=True)
        np.testing.assert_array_equal(train, ref.fit_transform(xtr))
        np.testing.assert_array_equal(test, ref.transform(xte))
        ref_score = MachineLearningPerfomer.evaluate_classification(
            list(zip(xtr, labels)), list(zip(xte, test_labels)))
        assert ref_score['accuracy'] == acc
        np.testing.assert_allclose(ref_score['error'], ll, atol=1e-12, rtol=0)
    overlap = len((a.train_hashes | b.train_hashes) & (a.test_hashes | b.test_hashes))
    return {'accuracy': acc, 'correct': int(np.sum(pred == test_labels)), 'test_n': 40,
            'label0_correct': int(np.sum(pred[:20] == 0)),
            'label1_correct': int(np.sum(pred[20:] == 1)),
            'test_log_loss': ll, 'train_test_distinct_text_collisions': overlap}


def evaluate(config, seed):
    authorized = seed in PROTOCOL['common_new_tree_seeds'] or [config, seed] in PROTOCOL['specific_old_tree_diagnostics']
    assert str(config) in PROTOCOL['settings'] and authorized
    where = ROOT / 'results' / f'config{config}_seed{seed}'
    where.mkdir(exist_ok=True)
    load_original_evaluator()
    install()
    tree = get_tree(config, seed)
    description_hash = digest(tree.describe())
    if [config, seed] in PROTOCOL['specific_old_tree_diagnostics']:
        saved = json.loads((ROOT / 'prior_tree_hashes.json').read_text())[str(seed)]
        assert saved['description_sha256'] == description_hash
        encoded = json.dumps(AUDIT, sort_keys=True, separators=(',', ':'), allow_nan=False)
        assert saved['categorical_canonical_sha256'] == digest(encoded)
    log(f'tree generated, hash={description_hash[:12]}')
    extractor = LanguageAgnosticFeatureExtractor()
    groups = {}
    hashes = []
    for leaf in range(16):
        path = 'root' + ''.join('.#' + str(int(ch) + 1) for ch in format(leaf, '04b'))
        for group in range(2):
            collection_seed = seed * 1000 + 11 * leaf + group + 1000000
            random.seed(collection_seed)
            np.random.seed(collection_seed)
            texts = [tree.root_document_distribution.generate_sample(path) for _ in range(100)]
            arr = Collection(texts, extractor)
            groups[leaf, group] = arr
            hashes.append(dict(leaf=leaf, group=group, path=path, seed=collection_seed,
                               mean_characters=sum(map(len, texts)) / len(texts),
                               sha256=arr.hash, distinct=len(set(texts))))
        if leaf % 4 == 3:
            log(f'leaf {leaf+1}/16 complete')
    save_csv(where / 'collections.csv', hashes)
    rows = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for a in range(16):
            for b in range(a, 16):
                score = pair_eval(groups[a, 0], groups[b, int(a == b)], a == 0 and b == 4)
                rows.append(dict(config=config, seed=seed, height=height(a,b), leaf_a=a,
                                 leaf_b=b, root_half=(a//8 if a//8 == b//8 else ''),
                                 **score))
    save_csv(where / 'pairs.csv', rows)
    by_h = Counter(row['height'] for row in rows)
    assert by_h == {0:16, 1:8, 2:16, 3:32, 4:64}
    status = dict(config=config, seed=seed, model_description_sha256=description_hash,
                  categorical_route_counts=Counter(x['mechanism'] for x in AUDIT),
                  full_text_feature_and_score_equivalence_checked_pair=[0,4],
                  equivalence=True, n_docs=3200, n_pairs=len(rows),
                  versions=[sys.version, np.__version__, scipy.__version__, sklearn.__version__],
                  warnings=Counter(f'{w.category.__name__}: {w.message}' for w in caught),
                  elapsed_seconds=time.monotonic()-START)
    (where / 'verified.json').write_text(json.dumps(status, indent=2))
    log('complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=int)
    parser.add_argument('seed', type=int)
    args = parser.parse_args()
    evaluate(args.config, args.seed)
