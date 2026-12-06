"""Select sibling tasks by exact equality of recorded topic settings, prior to scoring."""
import json
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1]/'chdg-text'


def sibling_tasks(name, folder, topic_names):
    tree = json.loads((folder / 'tree.json').read_text())
    theta = {node['node_id']: node['theta'] for node in tree['nodes'] if node['is_leaf']}
    predictions = pd.read_csv(HERE.parent/'decision-rule/policy_predictions.csv.gz').query('corpus == @name')
    assert len(predictions) == 800 and predictions.doc_id.nunique() == 800
    rows = []
    for task, group in predictions.groupby('pair_id'):
        leaves = sorted(set(x.rsplit('#',1)[0] for x in group.doc_id))
        a,b = leaves
        assert a.rsplit('.',1)[0] == b.rsplit('.',1)[0] and len(group) == 100
        changes = [key for key in theta[a] if theta[a][key] != theta[b][key]]
        assert changes
        rows.append(dict(corpus=name,task=task,leaf_a=a,leaf_b=b,
                         topic_changes=len(set(changes)&topic_names),
                         changed_dimensions='|'.join(changes),n=len(group),correct=int(group.correct.sum())))
    return rows


if __name__ == '__main__':
    settings = json.loads((DATA/'parameters.json').read_text())
    topic_names = {s['name'] for s in settings if s['group']=='topic'}
    assert len(topic_names)==8
    rows = []
    for corpus,folder in [('default42',DATA),('default43',DATA/'default-43'),('cfgA',DATA/'config-A')]:
        rows.extend(sibling_tasks(corpus,folder,topic_names))
    table = pd.DataFrame(rows)
    table.to_csv(HERE/'sibling_topic_controls.csv',index=False)
    for corpus, tasks in table.groupby('corpus'):
        matched = tasks.query('topic_changes == 0')
        print(corpus, len(matched), int(matched.correct.sum()),int(matched.n.sum()),list(matched.correct))
