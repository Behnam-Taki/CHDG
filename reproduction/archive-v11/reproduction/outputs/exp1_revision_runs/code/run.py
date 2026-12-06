"""Execute each specified tree in a separate process and record all exits."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
cfg = json.loads((root/'protocol.json').read_text())
tasks = ([tuple(x) for x in cfg['specific_old_tree_diagnostics']] +
         [(int(config), seed) for seed in cfg['common_new_tree_seeds'] for config in cfg['settings']])
os.environ['PYTHONHASHSEED']='0'
def run(task):
    c, s = task
    log = root/'results'/f'config{c}_seed{s}.log'
    with log.open('w') as f:
        p = subprocess.run([sys.executable, str(root/'code/compare_trees.py'), str(c), str(s)],
                           stdout=f, stderr=subprocess.STDOUT)
    print(c, s, p.returncode, flush=True)
    return [c,s,p.returncode]
if __name__ == '__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        status = list(pool.map(run, tasks))
    (root/'run_status.json').write_text(json.dumps(status))
    sys.exit(1 if any(x[2] for x in status) else 0)
