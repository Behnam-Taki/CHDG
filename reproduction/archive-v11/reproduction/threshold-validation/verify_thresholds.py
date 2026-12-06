"""Independently verify the official-split baselines from archived decisions and the fixed V2 source."""
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official',type=Path,required=True,help='Directory produced by compare_thresholds.py')
    parser.add_argument('--source-decisions',type=Path,required=True,help='V2 policy_predictions.csv.gz')
    args=parser.parse_args()
    root=args.official
    manifest=pd.read_csv(root/'official_partition.csv.gz',dtype={'doc_id':str})
    scores=pd.read_csv(root/'official_predictions.csv.gz',float_precision='round_trip',dtype={'doc_id':str})
    assert len(manifest)==manifest.doc_id.nunique()==manifest.text_sha256.nunique()
    assert manifest.groupby('split').size().to_dict()=={'dev':3258,'test':3326,'train':3760}
    source=pd.read_csv(args.source_decisions,float_precision='round_trip')
    source=source[source.corpus.eq('default42')]
    assert len(source)==source.text_sha256.nunique()==800
    assert not (set(manifest.text_sha256)&set(source.text_sha256))
    cols=['split','doc_id','text_sha256','class_id','pair_id','parent']
    assert scores[cols].sort_values('doc_id').reset_index(drop=True).equals(manifest.loc[manifest.split.ne('train'),cols].sort_values('doc_id').reset_index(drop=True))
    assert np.array_equal(scores.correct,scores.prediction==scores.class_id)
    assert np.allclose(scores.confidence,np.maximum(scores.p_class_b,1-scores.p_class_b))
    reference=pd.read_csv(root/'official_thresholds.csv',float_precision='round_trip').set_index('method')
    validation=scores[scores.split.eq('dev')]
    test=scores[scores.split.eq('test')]
    order={'source42':source,'target_dev':validation,'test_budget_oracle':test}
    checks={}
    for name,cohort in order.items():
        cutoff=float(np.quantile(cohort.confidence,.25))
        counts=test.assign(keep=test.confidence>=cutoff)
        accepted=int(counts.keep.sum())
        errors=int((counts.keep & ~counts.correct).sum())
        random_expected=sum(len(pair)*pair.keep.mean()*(1-pair.correct.mean()) for _,pair in counts.groupby('pair_id'))
        row=reference.loc[name]
        assert abs(row.threshold-cutoff)<1e-15 and row.n==len(test)
        assert row.accepted==accepted and row.auto_wrong==errors
        assert abs(row.accepted_accuracy-(1-errors/accepted))<1e-12
        assert abs(row.matched_random_wrong_per100-100*random_expected/len(test))<1e-12
        checks[name]={'calibration_inputs':len(cohort),'test_score_ties_at_cutoff':int(test.confidence.eq(cutoff).sum()),
                      'automatic_test_assignments':accepted,'automatic_test_errors':errors,'calibration_scores_equal_cutoff':int(cohort.confidence.eq(cutoff).sum())}
    (root/'verification.json').write_text(json.dumps({'source_document_overlap':0,'child_decisions_checked':len(test),
        'global_unique_official_documents':len(manifest),'numeric_checks':checks},indent=2)+'\n')
    print(json.dumps(checks,indent=2))


if __name__=='__main__':main()
