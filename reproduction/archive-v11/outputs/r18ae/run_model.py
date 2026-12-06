"""Measure directional reconstruction on hash-verified document pools of a retained archived model."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','LOKY_MAX_CPU_COUNT'):
    os.environ[key]='1'
if os.environ.get('PYTHONHASHSEED')!='0':
    raise SystemExit('Set PYTHONHASHSEED=0 before launching')

import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
import warnings

import numpy as np
import sklearn
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

BASE=Path(__file__).resolve().parent
if len(sys.argv) not in (2,3):
    raise SystemExit("Usage: PYTHONHASHSEED=0 python run_model.py MODEL_ID [COLLECTION_WORKERS]")
MODEL=int(sys.argv[1])
WORKERS=int(sys.argv[2]) if len(sys.argv)>2 else 3
assert MODEL in json.loads((BASE/'protocol.json').read_text())['model_ids'] and 1<=WORKERS<=8
OUT=BASE/'results'/str(MODEL)
OUT.mkdir(exist_ok=True,parents=True)
ROOT=BASE.parents[1]
PREVIOUS=ROOT/'outputs/rev14_screen'
sys.path.insert(0,str(PREVIOUS))
from decode import load_state
import compare_trees as original

START=time.monotonic()
CHECKS={(0,0),(0,4),(15,0)}
FAMILIES=('reconstruction_mse','mae_error','max_error','min_error','std_error')


def read_rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def sha(value):
    return hashlib.sha256(value).hexdigest()


def load_group(record):
    original.load_original_evaluator()
    raw=(ROOT/'upload'/f'model_#{MODEL}').read_bytes()
    assert sha(raw)==json.loads((PREVIOUS/'results'/str(MODEL)/'state.json').read_text())['sha256']
    model,_=load_state(raw)
    seed=int(record['seed'])
    random.seed(seed)
    np.random.seed(seed)
    docs=[model.root_document_distribution.generate_sample(record['path']) for _ in range(100)]
    native=original.LanguageAgnosticFeatureExtractor()
    group=original.Collection(docs,native)
    assert len(docs)==int(record['documents'])==100
    assert sum(map(len,docs))==int(record['characters'])
    assert len(set(docs))==int(record['distinct_texts'])
    assert group.hash==record['sha256']
    if int(record['group'])==0:
        # Collection retains totals for only the first 80 classifier training texts.
        # Reconstruction fits a vocabulary from all 100 source documents in order.
        for doc in docs[80:]:
            group.ngram_totals.update(native._extract_ngrams(doc))
    return (int(record['slot']),int(record['group'])),group


def fit_source(x):
    scaler=StandardScaler(with_mean=True,with_std=True)
    scaled=scaler.fit_transform(x)
    d=scaled.shape[1]
    outer=min(512,max(64,d//2))
    inner=max(64,d//4)
    model=MLPRegressor(hidden_layer_sizes=(outer,inner,outer),activation='relu',
                       learning_rate_init=.001,solver='adam',max_iter=400,random_state=42,
                       early_stopping=True,n_iter_no_change=15,verbose=False)
    model.fit(scaled,scaled)
    return scaler,model


def evaluate_target(scaler,model,x):
    scaled=scaler.transform(x)
    delta=scaled-model.predict(scaled)
    per_sample=(delta**2).mean(axis=1)
    return {'reconstruction_mse':float((delta**2).mean()),'mae_error':float(np.abs(delta).mean()),
            'max_error':float(per_sample.max()),'min_error':float(per_sample.min()),
            'std_error':float(per_sample.std())}


def compare_with_native(source,target,x_source,x_target,observed):
    # Run the original extractors and end-to-end evaluator without using fitted cache.
    original.StandardScaler=StandardScaler
    original.MLPRegressor=MLPRegressor
    features=original.LanguageAgnosticFeatureExtractor(ngram_range=(2,4),max_ngrams=600,use_char_features=True)
    np.testing.assert_array_equal(x_source,features.fit_transform(source.texts))
    np.testing.assert_array_equal(x_target,features.transform(target.texts))
    reference=original.MachineLearningPerfomer.evaluate_autoencoder(source.texts,target.texts)
    diff={}
    for col in FAMILIES:
        baseline=float(reference['error' if col=='reconstruction_mse' else col])
        np.testing.assert_allclose(observed[col],baseline,rtol=2e-12,atol=1e-12)
        diff[col]=abs(observed[col]-baseline)
    return diff


def main():
    original.load_original_evaluator()
    records=read_rows(PREVIOUS/'results'/str(MODEL)/'collections.csv')
    assert len(records)==32
    by_path={r['path']:int(r['slot']) for r in records}
    prev_pairs=read_rows(PREVIOUS/'results'/str(MODEL)/'pairs.csv')
    canonical={(by_path[r['a']],by_path[r['b']]):int(r['lca_level']) for r in prev_pairs}
    assert len(canonical)==136
    groups={}
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for item,group in pool.map(load_group,records,chunksize=1):
            groups[item]=group
            if len(groups)%8==0:
                print(f'{len(groups)}/32 pool hashes verified, {time.monotonic()-START:.1f}s',flush=True)
    paths={int(r['slot']):r['path'] for r in records}
    pairs=[]
    sources=[]
    direct=[]
    for a in range(16):
        source=groups[a,0]
        chars=source.char_order
        grams=[gram for gram,_ in source.ngram_totals.most_common(600)]
        x_source=source.features(chars,grams)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always')
            scaler,fitted=fit_source(x_source)
            for b in range(16):
                h=(a^b).bit_length()
                pair=tuple(sorted((a,b)))
                assert canonical[pair]==h
                tg=int(a==b)
                target=groups[b,tg]
                x_target=target.features(chars,grams)
                metrics=evaluate_target(scaler,fitted,x_target)
                assert all(math.isfinite(v) for v in metrics.values()) and metrics['reconstruction_mse']>0
                if (a,b) in CHECKS:
                    diff=compare_with_native(source,target,x_source,x_target,metrics)
                    direct.append({'source_slot':a,'target_slot':b,'lca_level':h,
                                   'maximum_absolute_discrepancy':max(diff.values()),**diff})
                pairs.append({'model_id':MODEL,'source_slot':a,'target_slot':b,'source_path':paths[a],
                              'target_path':paths[b],'target_group':tg,'lca_level':h,
                              'canonical_direction':int((a,b) in canonical),
                              'n_source_docs':100,'n_target_docs':100,**metrics})
        sources.append({'source_slot':a,'fit_iterations':fitted.n_iter_,'dimension':x_source.shape[1],
                        'warnings':dict(Counter(str(w.message) for w in captured))})
        print(f'{a+1}/16 source models complete, {time.monotonic()-START:.1f}s',flush=True)
    assert len(pairs)==256 and len(sources)==16 and len(direct)==3
    levels=[]
    for level,(expected,canon_count) in enumerate(zip([16,16,32,64,128],[16,8,16,32,64])):
        rows=[r for r in pairs if r['lca_level']==level]
        values=[r['reconstruction_mse'] for r in rows]
        c=[r['reconstruction_mse'] for r in rows if r['canonical_direction']]
        assert len(values)==expected and len(c)==canon_count
        m=statistics.median(values)
        levels.append({'lca_level':level,'n_directions':len(values),'median_mse':m,
                       'log10_median_mse':math.log10(m),'n_canonical':len(c),
                       'median_canonical_mse':statistics.median(c)})
    original.save_csv(OUT/'ae_pairs.csv',pairs)
    original.save_csv(OUT/'ae_levels.csv',levels)
    original.save_csv(OUT/'native_checks.csv',direct)
    report={'model_id':MODEL,'wall_seconds':time.monotonic()-START,'pool_hashes_verified':32,
            'distinct_source_fits':16,'directed_pairs':len(pairs),'baseline_controls':16,
            'distinct_leaf_directions':240,'matched_classifier_canonical_pairs':136,
            'max_native_check_absolute_error':max(x['maximum_absolute_discrepancy'] for x in direct),
            'native_fits_for_validation':len(direct),'source_diagnostics':sources,'python':sys.version,
            'scikit_learn':sklearn.__version__,'numpy':np.__version__,'input_manifest_sha256':
            sha((PREVIOUS/'results'/str(MODEL)/'collections.csv').read_bytes())}
    (OUT/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(levels,flush=True)


if __name__=='__main__':
    main()
