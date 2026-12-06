"""Run the frozen panel, keeping logs and one exit status per model."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import json
import subprocess
import sys

root = Path(__file__).resolve().parent
settings = [(1, 2), (64, 4), (4, 2), (16, 2), (32, 2), (99, 2), (8, 2)]
env = dict(os.environ, PYTHONHASHSEED='0', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
def run(item):
    model, workers = item
    with (root/f'model_{model}.log').open('w') as log:
        r = subprocess.run([sys.executable,str(root/'run_model.py'),str(model),str(workers)],env=env,stdout=log,stderr=subprocess.STDOUT)
    print(f'model {model} exit {r.returncode}',flush=True)
    return [model,r.returncode]
if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=3) as pool:
        status=list(pool.map(run,settings))
    (root/'exits.json').write_text(json.dumps(status))
    sys.exit(any(code!=0 for _,code in status))
