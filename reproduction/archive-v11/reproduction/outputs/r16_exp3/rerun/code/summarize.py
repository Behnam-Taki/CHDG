"""Summarise all prespecified classifications with equal tree weights."""
from collections import Counter
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from statistics import mean, median

root = Path(__file__).resolve().parents[1]
protocol = json.loads((root / 'protocol.json').read_text())
new_seeds = protocol['common_new_tree_seeds']
expected = ([(int(c), s) for c in protocol['settings'] for s in new_seeds] +
            [tuple(x) for x in protocol['specific_old_tree_diagnostics']])
tree_rows, cfg_rows, branch_rows, all_pairs, delta_rows = [], [], [], [], []
profiles = {}
checks = {'docs': 0, 'verified_trees': 0, 'warnings': 0, 'nonzero_pair_collisions': 0,
          'category_proposals': Counter(), 'warning_descriptions': Counter()}
def save(name, rows):
    with (root / name).open('w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def acc(rows):
    return Fraction(sum(int(x['correct']) for x in rows), sum(int(x['test_n']) for x in rows))
for c,s in expected:
    path = root / 'results' / f'config{c}_seed{s}'
    stat = json.loads((path / 'verified.json').read_text())
    assert stat['equivalence']
    checks['docs'] += stat['n_docs']
    checks['verified_trees'] += 1
    checks['warnings'] += sum(stat['warnings'].values())
    checks['warning_descriptions'].update(stat['warnings'])
    checks['category_proposals'].update(stat['categorical_route_counts'])
    with (path / 'pairs.csv').open() as f:
        pairs = list(csv.DictReader(f))
    assert {int(x['seed']) for x in pairs} == {s}
    assert len({(x['leaf_a'],x['leaf_b']) for x in pairs}) == 136
    all_pairs.extend(pairs)
    checks['nonzero_pair_collisions'] += sum(int(x['train_test_distinct_text_collisions'])>0 for x in pairs)
    v = [acc([x for x in pairs if int(x['height']) == h]) for h in range(5)]
    profiles[c,s] = v
    group = 'new' if s in new_seeds else 'same_tree_diagnostic'
    strict = all(b>a for a,b in zip(v[1:], v[2:]))
    row = dict(config=c, seed=s, group=group, **{f'h{i}':float(val) for i,val in enumerate(v)},
               h3_minus_h2=float(v[3]-v[2]), h4_minus_h1=float(v[4]-v[1]),
               strict_h1_to_h4=int(strict), strict_h0_to_h4=int(strict and v[1]>v[0]))
    tree_rows.append(row)
    for half in range(2):
        sel = [p for p in pairs if p['root_half']==str(half)]
        a,b = [acc([p for p in sel if p['height']==str(h)]) for h in [2,3]]
        branch_rows.append(dict(config=c, seed=s, group=group,
                                root_half=half, h2=float(a), h3=float(b),
                                h3_minus_h2=float(b-a), h2_pairs=8, h3_pairs=16))
    for h in range(4):
        delta_rows.append(dict(config=c,seed=s,group=group,low_height=h,high_height=h+1,delta=float(v[h+1]-v[h])))
for c in map(int, protocol['settings']):
    a = [profiles[c,s] for s in new_seeds]
    means = [mean(x[h] for x in a) for h in range(5)]
    strict_count = sum(all(row[i+1] > row[i] for i in (1,2,3)) for row in a)
    row = dict(config=c, trees=len(a), **{f'h{i}':float(val) for i,val in enumerate(means)},
               h3_minus_h2=float(means[3]-means[2]), h4_minus_h1=float(means[4]-means[1]),
               trees_h3_gt_h2=sum(r[3]>r[2] for r in a),
               trees_h3_eq_h2=sum(r[3]==r[2] for r in a),
               trees_h4_gt_h1=sum(r[4]>r[1] for r in a), trees_strict_h1_to_h4=strict_count,
               means_strict_h1_to_h4=int(all(means[i+1]>means[i] for i in (1,2,3))))
    cfg_rows.append(row)
save('accuracy_by_tree.csv', tree_rows)
save('accuracy_by_setting.csv', cfg_rows)
save('branch_balanced.csv', branch_rows)
save('adjacent_deltas.csv', delta_rows)
save('all_pairs.csv', all_pairs)
checks['pair_fits']=len(all_pairs)
checks['primary_fits']=sum(row['group']=='new' for row in tree_rows)*136
checks['old_tree_diagnostic_fits']=sum(row['group']=='same_tree_diagnostic' for row in tree_rows)*136
checks['protocol_sha256'] = hashlib.sha256((root/'protocol.json').read_bytes()).hexdigest()
(root/'checks.json').write_text(json.dumps(checks, indent=2))
print(json.dumps(cfg_rows,indent=2),json.dumps(checks,indent=2))
