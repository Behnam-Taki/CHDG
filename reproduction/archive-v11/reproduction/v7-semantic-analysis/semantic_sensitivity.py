"""Tree-conditional proxy checks, frozen proxy-coordinate distances and matched tasks."""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from proxy_features import MAP, features

HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
DATA = REPRO.parent / "chdg-text"
sys.path.insert(0, str(DATA))
from parameters import ParameterSpace, SpaceConfig

FOLDERS = {"default42": DATA, "default43": DATA/"default-43", "cfgA": DATA/"config-A"}
S1 = REPRO/"outputs/semantic_results/data/s1_param_realization.csv"


def automorphisms(n):
    """Leaf images under independent branch flips in a complete binary tree."""
    if n == 1:
        return np.array([[0]], dtype=np.int8)
    child = automorphisms(n // 2)
    left = np.repeat(child, len(child), axis=0)
    right = np.tile(child + n // 2, (len(child), 1))
    return np.concatenate([np.column_stack([left, right]), np.column_stack([right, left])])


def holm(values):
    values = np.asarray(values)
    ix = np.argsort(values, kind="stable")
    corrected = np.empty(len(values))
    corrected[ix] = np.minimum(1, np.maximum.accumulate(values[ix] * np.arange(len(ix), 0, -1)))
    return corrected


def centred_integer_ranks(x):
    return np.rint(2 * rankdata(x) - len(x) - 1).astype(np.int32)


def exact_associations(corpus, docs, leaf_theta, group):
    leaf_features = pd.DataFrame([features(t) for t in docs.text])
    leaf_features['node_id'] = docs.node_id.to_numpy()
    means = leaf_features.groupby('node_id').mean()
    ordered = sorted(leaf_theta)
    assert list(means.index) == ordered
    params = pd.json_normalize([leaf_theta[k] for k in ordered])
    params['opening_style'] = (params.opening_style == 'question').astype(int)
    late = (docs.generated_at.str[:10] == '2026-11-15').groupby(docs.node_id).sum().loc[ordered].to_numpy()
    groups = {"tree": group}
    if corpus == "default42":
        assert np.sum(late) == 380
        groups["tree_and_batch"] = group[np.all(late[group] == late, axis=1)]
    results = []
    for parameter, (feature, sign) in MAP.items():
        if parameter not in params or params[parameter].nunique() < 2:
            continue
        x = centred_integer_ranks(params[parameter].astype(float))
        y = centred_integer_ranks(means[feature])
        observed = x @ y
        scale = np.linalg.norm(x) * np.linalg.norm(y)
        rho = observed / scale if scale else np.nan
        for null_name, perms in groups.items():
            dots = x[perms] @ y
            results.append(dict(corpus=corpus, parameter=parameter, feature=feature, expected_sign=sign,
                                rho=rho, null=null_name, group_size=len(perms),
                                p_exact=np.mean(abs(dots) >= abs(observed)), n_parameter_values=len(set(x))))
    out = pd.DataFrame(results)
    out["p_holm"] = out.groupby("null").p_exact.transform(holm)
    return out, means


def projected_distance(spec, left, right, selected):
    """Coarsen to tested S1 coordinates. Four topics retain one simplex weight."""
    a, b = left[spec.name], right[spec.name]
    if spec.name == "topic_mix":
        labels = [entry.split(".", 1)[1] for entry in selected if entry.startswith("topic_mix.")]
        a = np.array([a[label] for label in labels] + [round(1 - sum(a[label] for label in labels), 12)])
        b = np.array([b[label] for label in labels] + [round(1 - sum(b[label] for label in labels), 12)])
        return 0. if np.array_equal(a,b) else spec.distance(a,b)
    if spec.name == "opening_style":
        return float((a == 'question') != (b == 'question'))
    return spec.distance(spec.from_json(a), spec.from_json(b))


def projected_rows(corpus, leaf_theta, space, selection, base, predictions, means, docs):
    rows, cases = [], []
    subset = {p.split(".", 1)[0] for p in selection}
    specs = [s for s in space.specs if s.name in subset]
    total_weight = sum(s.weight for s in specs)
    registry = {s.name:s.group for s in space.specs}
    for a, b in combinations(sorted(leaf_theta), 2):
        left, right = leaf_theta[a], leaf_theta[b]
        changed = [s for s in registry if left[s] != right[s]]
        changed_groups = sorted({registry[s] for s in changed})
        v = sum(s.weight * projected_distance(s,left,right,selection)**2 for s in specs)
        rows.append(dict(leaf_a=a,leaf_b=b,subset_distance=np.sqrt(v / total_weight),
                         number_groups_changed=len(changed_groups)))
        if len(changed_groups) == 1:
            records = predictions[predictions.doc_id.str.rsplit('#', n=1).str[0].isin([a,b])]
            assert len(records) == records.doc_id.nunique() == 100 and records.pair_id.nunique() == 1
            changes = {s:[left[s],right[s]] for s in changed}
            nuisance = records.merge(docs[['key','node_id','persona','seed_words']],
                                     left_on='doc_id',right_on='key',validate='one_to_one')
            by_persona = nuisance.groupby(['persona','node_id']).correct.agg(['mean','size'])
            shared = by_persona['mean'].unstack().dropna()
            common_n = by_persona['size'].unstack().loc[shared.index].sum().sum()
            seed_counts = pd.crosstab(nuisance.seed_words,nuisance.node_id)
            cases.append(dict(corpus=corpus,leaf_a=a,leaf_b=b,registered_changes=json.dumps(changes),
                              group=changed_groups[0],number_fixed=60-len(changed),n=len(records),
                              correct=int(records.correct.sum()),a_repeat_proxy=means.at[a,'repeated_bigram_share'],
                              b_repeat_proxy=means.at[b,'repeated_bigram_share'],
                              shared_personas=len(shared),shared_persona_docs=int(common_n),
                              equal_persona_and_leaf_accuracy=shared.mean(axis=1).mean(),
                              common_seed_triples=int((seed_counts.min(axis=1)>0).sum())))
    pair_frame = base.merge(pd.DataFrame(rows),on=["leaf_a","leaf_b"],validate='one_to_one')
    assert len(pair_frame) == 120
    return pair_frame, cases


def distance_summary(frame):
    summary = []
    for corpus, part in frame.groupby('corpus', sort=False):
        for key in ['level','full_distance','topic_distance','subset_distance']:
            x=part[key].round(10).to_numpy()
            y=part.text_distance.to_numpy()
            ranks=pd.DataFrame({'x':rankdata(x),'y':rankdata(y),'level':part.level.to_numpy()})
            residual=ranks[['x','y']]-ranks.groupby('level')[['x','y']].transform('mean')
            summary.append(dict(corpus=corpus, predictor=key, rho=spearmanr(x,y).statistic,
                                within_level=residual.x.corr(residual.y) if key!='level' else np.nan))
    return pd.DataFrame(summary)


def task_summary(name, predictions, matched):
    predictions=predictions[predictions.pair_id.isin(matched.task)]
    counts=predictions.groupby('pair_id').correct.agg(['sum','size'])
    expected=matched.set_index('task').loc[counts.index]
    assert np.array_equal(counts['sum'],expected.correct) and np.array_equal(counts['size'],expected.n)
    assert len(predictions)==predictions['doc_id'].nunique()==predictions.text_sha256.nunique()
    rates=counts['sum']/counts['size']
    return dict(corpus=name,n_pairs=len(counts),correct=predictions.correct.sum(),distinct_docs=len(predictions),
                min_task_accuracy=rates.min(),max_task_accuracy=rates.max())


def main():
    group = automorphisms(16)
    assert group.shape==(32768,16) and len(np.unique(group, axis=0))==len(group)
    ids=np.arange(16)
    levels=np.ceil(np.log2(1+(ids[:,None]^ids[None,:]))).astype(int)
    for indices in np.array_split(group,128):
        assert np.all(levels[indices[:,:,None],indices[:,None,:]] == levels)
    old=pd.read_csv(S1)
    selection=sorted(old.loc[old.p_holm < .05,'parameter'])
    assert len(selection)==15 and len(set(x.split('.')[0] for x in selection))==12
    geometry=pd.read_csv(REPRO/'control-checks/semantic_leaf_pairs.csv')
    oof=pd.read_csv(REPRO/'decision-rule/policy_predictions.csv.gz')
    siblings=pd.read_csv(REPRO/'control-checks/sibling_topic_controls.csv')
    space=ParameterSpace.from_file(DATA/'parameters.json',SpaceConfig())
    all_res,all_pairs,all_cases,all_tasks=[],[],[],[]
    for corpus, folder in FOLDERS.items():
        tree=json.loads((folder/'tree.json').read_text())
        records=pd.DataFrame([json.loads(x) for x in (folder/'texts.jsonl').read_text().splitlines()])
        assert len(records)==records.key.nunique()==800 and records.tree_id.unique().tolist()==[tree['tree_id']]
        leaf_theta={n['node_id']:n['theta'] for n in tree['nodes'] if n['is_leaf']}
        ref=geometry.query('corpus == @corpus')
        assert ref.tree_id.unique().tolist()==[tree['tree_id']] and set(leaf_theta)==set(records.node_id)
        paths=[tuple(int(s[1:])-1 for s in leaf.split('.')[1:]) for leaf in sorted(leaf_theta)]
        assert paths==[tuple(map(int, f'{i:04b}')) for i in range(16)]
        res, means=exact_associations(corpus,records,leaf_theta,group)
        if corpus=="default42":
            correspond=old.merge(res[res.null=='tree'],on='parameter',validate='one_to_one')
            assert len(correspond)==len(old)==35 and np.allclose(correspond.rho_x,correspond.rho_y,atol=1e-12)
        predictions=oof.query('corpus == @corpus')
        assert len(predictions)==predictions.doc_id.nunique()==800
        pairs,cases=projected_rows(corpus,leaf_theta,space,selection,ref,predictions,means,records)
        all_res.append(res)
        all_pairs.append(pairs)
        all_cases.extend(cases)
        all_tasks.append(task_summary(corpus,predictions,siblings.query('corpus == @corpus and topic_changes == 0')))
    association=pd.concat(all_res,ignore_index=True)
    all_pairs=pd.concat(all_pairs,ignore_index=True)
    association.to_csv(HERE/'exact_proxy_tests.csv',index=False)
    all_pairs.to_csv(HERE/'projected_leaf_pairs.csv',index=False)
    summary=distance_summary(all_pairs)
    summary.to_csv(HERE/'distance_summary.csv',index=False)
    original=pd.read_csv(REPRO/'control-checks/semantic_geometry.csv')
    check=summary.merge(original,left_on=['corpus','predictor'],right_on=['corpus','description'])
    assert len(check)==9 and np.allclose(check.rho_x,check.rho_y)
    assert np.allclose(check.within_level,check.within_level_rank_correlation,equal_nan=True)
    pd.DataFrame(all_cases).to_csv(HERE/'one_group_pairs.csv',index=False)
    pd.DataFrame(all_tasks).to_csv(HERE/'matched_task_summary.csv',index=False)
    groups=association.groupby(['corpus','null']).agg(tests=('p_exact','size'),group_size=('group_size','first'),
                  discoveries=('p_holm',lambda p: (p <= .05).sum())).reset_index()
    groups.to_csv(HERE/'exact_proxy_summary.csv',index=False)
    print(groups.to_string(index=False))
    print(summary.to_string(index=False))
    print(pd.DataFrame(all_cases).to_string(index=False))
    print(pd.DataFrame(all_tasks).to_string(index=False))
    print('Proxy mapping covers',len({p.split('.')[0] for p in MAP}),'of the 60 registered controls.')
    print('Reference varying tested names',len({p.split('.')[0] for p in old.parameter}), 'of 60.')


if __name__ == '__main__':
    main()
