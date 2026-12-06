"""Compute descriptive results for every supplied state from integer test counts."""
from fractions import Fraction
import csv
import json
from pathlib import Path

BASE=Path(__file__).resolve().parent
config=json.loads((BASE/'protocol.json').read_text())
summary=[]
results=[]
checks=[]
for k in config['models']:
    dest=BASE/'results'/str(k)
    with (dest/'pairs.csv').open() as f:
        pairs=list(csv.DictReader(f))
    verified=json.loads((dest/'verified.json').read_text())
    assert verified['model_id']==k and len(pairs)==136 and verified['documents']==3200
    checks.append(verified)
    means=[]
    for h in range(5):
        at=[r for r in pairs if int(r['lca_level'])==h]
        n=sum(int(r['test_n']) for r in at)
        right=sum(int(r['correct']) for r in at)
        assert n==40*len(at)
        mu=Fraction(right,n)
        means.append(mu)
        results.append(dict(model_id=k,lca_level=h,arity=verified['arity'],depth=verified['depth'],
            parent_tree_leaves=verified['eligible_leaves'],evaluated_leaves=16,pairs=len(at),test_correct=right,
            test_decisions=n,accuracy=float(mu)))
    row=dict(model_id=k,pos_labels=verified['n_pos'],lexical_banks=verified['banks'],depth=verified['depth'],arity=verified['arity'],parent_tree_leaves=verified['eligible_leaves'],evaluated_leaves=16,initial_scale=verified['initial_scale'],decay=verified['decay'])
    row.update({f'level{h}':float(m) for h,m in enumerate(means)})
    row.update(level3_minus_level2=float(means[3]-means[2]),strict_levels0_4=all(a<b for a,b in zip(means,means[1:])),strict_levels1_4=all(a<b for a,b in zip(means[1:],means[2:])),train_test_colliding_pairs=verified['train_test_colliding_pairs'],warning_count=sum(verified['warnings'].values()))
    summary.append(row)

for path,rows in [('screen_summary.csv',summary),('screen_levels.csv',results)]:
    with (BASE/path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
assert len(results)==40 and len(summary)==8
print(json.dumps({r['model_id']:[round(r[f'level{h}'],5) for h in range(5)] for r in summary}))
manifest={
    'completed_states': [r['model_id'] for r in summary],
    'pairs': sum(s['pairs'] for s in checks),
    'documents': sum(s['documents'] for s in checks),
    'pairs_with_train_test_text_overlap': sum(s['train_test_colliding_pairs'] for s in checks),
    'warnings': sum(sum(s['warnings'].values()) for s in checks),
    'checks_strict_levels0_4': sum(r['strict_levels0_4'] for r in summary),
    'checks_strict_levels1_4': sum(r['strict_levels1_4'] for r in summary),
    'level3_greater_level2': sum(r['level3_minus_level2']>0 for r in summary),
}
(BASE/'completed.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest))
