"""Launch every pre-specified evaluation in a clean process."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import subprocess
import sys

HERE=Path(__file__).resolve().parent
models=json.loads((HERE/"protocol.json").read_text())["models"]
env=dict(os.environ, PYTHONHASHSEED='0', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1', LOKY_MAX_CPU_COUNT='1')

def worker(model):
    with (HERE/f'run_{model}.log').open('w') as f:
        rc=subprocess.run([sys.executable,str(HERE/'run.py'),str(model)],env=env,stdout=f,stderr=subprocess.STDOUT).returncode
    print(model,rc,flush=True)
    return [model,rc]

if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=3) as pool:
        stats=list(pool.map(worker,models))
    (HERE/'exits.json').write_text(json.dumps(stats))
    sys.exit(int(any(rc for _,rc in stats)))
