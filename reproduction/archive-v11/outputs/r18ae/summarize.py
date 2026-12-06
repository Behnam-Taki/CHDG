"""Verify pairwise scores and apply the stated illustration rule."""
from fractions import Fraction
from collections import Counter
from pathlib import Path
from statistics import median
import csv
import json
import math

here = Path(__file__).resolve().parent
project = here.parents[1]
def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))
def write(path, records):
    with path.open('w', newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)
def increasing(values):
    return all(y>x for x,y in zip(values,values[1:]))

def audit_model(model):
    folder=here/'results'/str(model)
    pairs=read(folder/'ae_pairs.csv')
    levels=read(folder/'ae_levels.csv')
    native=read(folder/'native_checks.csv')
    audit=json.loads((folder/'audit.json').read_text())
    classifications=read(folder/'classification_pairs.csv')
    assert all(int(r['model_id'])==model for r in pairs+classifications)
    assert len(native)==3
    assert {(int(r['source_slot']),int(r['target_slot'])) for r in pairs}=={(a,b) for a in range(16) for b in range(16)}
    assert len(pairs)==256 and len(classifications)==136
    assert audit['pool_hashes_verified']==32 and audit['distinct_source_fits']==16 and audit['model_id']==model
    assert all(int(r['n_source_docs'])==int(r['n_target_docs'])==100 for r in pairs)
    assert len({(r['a'],r['b']) for r in classifications})==136
    assert all(int(r['test_n'])==40 for r in classifications)
    rlevels=sorted(levels,key=lambda x:int(x['lca_level']))
    assert [int(row['lca_level']) for row in rlevels]==list(range(5))
    mse,acc=[],[]
    for h in range(5):
        a=[float(r['reconstruction_mse']) for r in pairs if int(r['lca_level'])==h]
        c=[r for r in classifications if int(r['lca_level'])==h]
        assert len(a)==[16,16,32,64,128][h] and len(c)==[16,8,16,32,64][h]
        m=median(a)
        assert m==float(rlevels[h]['median_mse'])
        assert math.isclose(math.log10(m),float(rlevels[h]['log10_median_mse']),rel_tol=1e-14,abs_tol=1e-15)
        mse.append(m)
        acc.append(Fraction(sum(int(r['correct']) for r in c),len(c)*40))
    return {'model_id':model,**{f'median_mse_h{h}':v for h,v in enumerate(mse)},
            **{f'log10_median_mse_h{h}':math.log10(v) for h,v in enumerate(mse)},
            **{f'mean_accuracy_h{h}':float(v) for h,v in enumerate(acc)},
            'ae_strict':increasing(mse),'accuracy_strict':increasing(acc),'both_strict':increasing(mse) and increasing(acc),
            'verified_document_sets':32,'validated_directions':len(native),
            'native_check_max_discrepancy':max(float(r['maximum_absolute_discrepancy']) for r in native)}

def main():
    models=json.loads((here/'protocol.json').read_text())['model_ids']
    out=[audit_model(m) for m in models]
    write(here/'eight_tree_profiles.csv',out)
    joint=[r['model_id'] for r in out if r['both_strict']]
    report={'models':models,'n_models':len(models),'jointly_increasing':joint,'illustrative_model':min(joint) if joint else None,
            'strict_ae':sum(r['ae_strict'] for r in out),'strict_accuracy':sum(r['accuracy_strict'] for r in out),
            'ae_rises_2_to_3':sum(r['median_mse_h3']>r['median_mse_h2'] for r in out),
            'document_sets_verified':sum(r['verified_document_sets'] for r in out),
            'distinct_directional_comparisons':len(out)*256,
            'classification_tasks':len(out)*136,
            'native_checks':sum(r['validated_directions'] for r in out),
            'max_native_discrepancy':max(r['native_check_max_discrepancy'] for r in out)}
    (here/'selection.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
if __name__=='__main__':
    main()
