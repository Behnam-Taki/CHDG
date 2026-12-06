"""Randomised paired 30-text pilot. Commands: plan, collect, analyse."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "chdg-text"
SEED = 20261205
ARMS = {"length_words": (0.2, 0.8), "ends_with_question": (False, True)}


def fingerprint(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def atomic(path, text):
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        f.write(text)
        tmp = Path(f.name)
    os.replace(tmp, path)


def dump(path, value):
    atomic(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def plan(root):
    import numpy as np
    sys.path.insert(0, str(ASSETS))
    from parameters import ParameterSpace, SpaceConfig
    from prompting import NuisanceSampler, PromptBuilder

    space = ParameterSpace.from_file(ASSETS / "parameters.json", SpaceConfig())
    sampler = NuisanceSampler.from_files(ASSETS / "personas.json", ASSETS / "seed_words.json", 3)
    builder = PromptBuilder(space)
    tree = json.loads((ASSETS / "default-43/tree.json").read_text(encoding="utf-8"))
    leaf = min((node for node in tree["nodes"] if node["is_leaf"]), key=lambda n: n["node_id"])
    baseline = space.from_json(leaf["theta"])
    jobs = []
    sequence = random.Random(SEED)
    rng = np.random.default_rng(SEED)
    blocks = ["length_words"] * 8 + ["ends_with_question"] * 7
    sequence.shuffle(blocks)
    for block, factor in enumerate(blocks, 1):
        nuisance = sampler.sample(rng)
        allocation = [0, 1]
        sequence.shuffle(allocation)
        for arm in allocation:
            theta = dict(baseline)
            theta[factor] = ARMS[factor][arm]
            prompt = builder.build(theta, nuisance)
            jobs.append(dict(id=f"J{len(jobs)+1:02d}", block=block, factor=factor,
                             arm=arm, requested=space.prompt_values(theta)[factor],
                             persona=nuisance.persona, words=nuisance.words,
                             sha256=fingerprint(prompt), prompt=prompt))
    data = dict(version=1, seed=SEED, tree=tree["tree_id"], leaf=leaf["node_id"], jobs=jobs)
    assert len(jobs)==30
    root.mkdir(parents=True, exist_ok=True)
    path = root / "plan.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != json.loads(json.dumps(data)):
        raise ValueError("A different plan already exists in this directory.")
    dump(path, data)
    pdir = root / "prompts"
    pdir.mkdir(exist_ok=True)
    for job in jobs:
        atomic(pdir / (job["id"]+".txt"), job["prompt"])
    print(f"30 prompts (15 matched pairs) prepared in {root}")


def read_jobs(root):
    obj = json.loads((root/"plan.json").read_text(encoding="utf-8"))
    jobs = obj["jobs"]
    if len(jobs)!=30 or len({j["id"] for j in jobs})!=30:
        raise ValueError("Expected 30 distinct planned slots.")
    if any(fingerprint(j["prompt"])!=j["sha256"] for j in jobs):
        raise ValueError("Prompt digest mismatch.")
    return jobs


def collect(root, model, runner, timeout):
    import fcntl
    if not runner:
        raise ValueError("Supply a stateless prompt-to-text command after --runner.")
    root.mkdir(parents=True,exist_ok=True)
    with (root/".collect.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = read_jobs(root)
        target = root/"records"
        target.mkdir(exist_ok=True)
        for job in jobs:
            dest = target/(job["id"]+".json")
            if dest.exists():
                old=json.loads(dest.read_text(encoding="utf-8"))
                if old["sha256"]!=job["sha256"] or old["model"]!=model:
                    raise ValueError("Model or prompt changed across a resumed run.")
                if old["status"]=="in_flight":
                    raise ValueError(f"{job['id']}: unresolved request; inspect the provider record before continuing.")
                continue
            record=dict(id=job["id"],sha256=job["sha256"],model=model,status="in_flight",
                        utc=datetime.now(timezone.utc).isoformat())
            dump(dest,record)
            try:
                res=subprocess.run(runner,input=job["prompt"],text=True,encoding="utf-8",
                                   capture_output=True,timeout=timeout,check=False)
                record.update(status="ok" if res.returncode==0 and res.stdout.strip() else "failed",
                              returncode=res.returncode,text=res.stdout if res.returncode==0 else "")
            except (OSError, subprocess.TimeoutExpired) as exc:
                record.update(status="failed",failure=type(exc).__name__,text="")
            dump(dest,record)
            if record["status"]=="failed":
                raise SystemExit(f"{job['id']}: provider failed. Failure recorded. Check service before resuming.")
        print("Collection completed.")


def outcome(factor, text):
    if factor=="length_words":
        return len(text.split())
    # Strip trailing closers, leaving sentence-final punctuation intact.
    return int(text.rstrip().rstrip("\"'”’»)]}").rstrip().endswith("?"))


def randomisation_p(diffs):
    stat=abs(sum(diffs))
    extreme=sum(abs(sum(s*x for s,x in zip(signs,diffs)))>=stat
                for signs in itertools.product((-1,1),repeat=len(diffs)))
    return extreme/(2**len(diffs))


def analyse(root):
    jobs=read_jobs(root)
    result={}
    for factor in ARMS:
        blocks={}
        failures=[]
        models=set()
        for job in (j for j in jobs if j["factor"]==factor):
            p=root/"records"/(job["id"]+".json")
            if not p.exists():
                raise ValueError("Collection is incomplete: "+job["id"])
            row=json.loads(p.read_text(encoding="utf-8"))
            if row["id"]!=job["id"] or row["sha256"]!=job["sha256"]:
                raise ValueError("Response is linked to another prompt.")
            models.add(row["model"])
            if row["status"]=="in_flight":
                raise ValueError("An outstanding request remains.")
            if row["status"]!="ok" or not row["text"].strip():
                failures.append(dict(id=job["id"],arm=job["arm"]))
                continue
            blocks.setdefault(job["block"],{})[job["arm"]]=outcome(factor,row["text"])
        if len(models)!=1:
            raise ValueError("Multiple generation models in one study.")
        diffs=[pair[1]-pair[0] for pair in blocks.values() if len(pair)==2]
        entry=dict(model=models.pop(),completed_pairs=len(diffs),failures=failures,differences=diffs)
        if diffs:
            entry["mean_high_minus_low"]=sum(diffs)/len(diffs)
        # A failed response can be treatment-dependent, so no confirmatory p for that factor.
        if not failures:
            entry["p_exact_two_sided"]=randomisation_p(diffs)
        result[factor]=entry
    if len({r["model"] for r in result.values()})!=1:
        raise ValueError("The prespecified study uses a single model.")
    ordered=sorted(result.values(),key=lambda r:r.get("p_exact_two_sided",1.0))
    last=0
    for i,entry in enumerate(ordered):
        if "p_exact_two_sided" in entry:
            last=max(last,min(1,(2-i)*entry["p_exact_two_sided"]))
            entry["p_holm"]=last
    dump(root/"analysis.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    for action in ["plan","collect","analyse"]:
        p=sub.add_parser(action)
        p.add_argument("directory",type=Path)
        if action=="collect":
            p.add_argument("--model",required=True,help="Fixed provider, model and settings identifier")
            p.add_argument("--timeout",type=int,default=180)
            p.add_argument("--runner",nargs=argparse.REMAINDER,required=True)
    args=parser.parse_args()
    if args.action=="plan":
        plan(args.directory)
    elif args.action=="analyse":
        analyse(args.directory)
    else:
        collect(args.directory,args.model,args.runner,args.timeout)
