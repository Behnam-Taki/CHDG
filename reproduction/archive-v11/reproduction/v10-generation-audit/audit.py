"""Evaluate the archived response checker on the final retained records without an LLM."""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

SOURCE_SHA256 = "04aec6684c04a3f4ee094ea877ca8e68bf44d0ae2f6bf1c3d3a9e50756e0bb03"
SETTINGS = dict(REJECT_AGENT_NARRATION=True, MAX_TEXT_CHARS=12_000,
                MIN_LENGTH_RATIO=0.4, MAX_LENGTH_RATIO=2.0)
MIN_CHARS = 30
PREAMBLE = True
TARGET = re.compile(r'"length_words"\s*:\s*(\d+)')
CORPORA = [("default42",""),("default43","default-43"),("configA","config-A")]

def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_checker(path):
    # Extract the pure function and its three regex constants; do not import the LLM client.
    assert sha256_file(path)==SOURCE_SHA256
    module=ast.parse(path.read_text(encoding="utf-8"))
    wanted={"_META_PREAMBLE","_NARRATION_HEAD","_NARRATION_TAIL"}
    nodes=[n for n in module.body if
           (isinstance(n,ast.FunctionDef) and n.name=="check_text") or
           (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in wanted for t in n.targets))]
    assert len(nodes)==4
    env={"re":re,"settings":SimpleNamespace(**SETTINGS)}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),"exec"),env)
    return env["check_text"]

def inspect(path, checker, leak_lists, raw_names):
    rows=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert len(rows)==len({r["key"] for r in rows})==len({r["text"] for r in rows})==800
    ids={r["tree_id"] for r in rows}
    assert len(ids)==1 and set(Counter(r["node_id"] for r in rows).values())=={50}
    counts={name:Counter() for name in leak_lists}
    ratios=[]
    chars=[]
    attempt_counts=Counter()
    models=Counter()
    leaked=Counter()
    all_fields=sorted(set.union(*(set(r) for r in rows)))
    for row in rows:
        text=row["text"]
        targets=TARGET.findall(row["prompt"])
        assert len(targets)==1
        target=int(targets[0])
        assert target>0
        chars.append(len(text))
        ratios.append(len(text.split())/target)
        attempt_counts[row["attempts"]]+=1
        models[row["provider"]+" / "+row["model"]]+=1
        for name,leaks in leak_lists.items():
            outcome=checker(text,min_chars=MIN_CHARS,reject_preamble=PREAMBLE,leak_names=leaks,target=target)
            counts[name]["passed" if outcome is None else outcome]+=1
        for token in raw_names:
            if token in text.lower():
                leaked[token]+=1
    return dict(tree_id=ids.pop(),texts_sha256=sha256_file(path),records=len(rows),saved_fields=all_fields,
                dates=dict(sorted(Counter(r['generated_at'][:10] for r in rows).items())),
                model=dict(models),attempts=dict(sorted(attempt_counts.items())),
                min_chars=min(chars),max_chars=max(chars),min_word_ratio=min(ratios),max_word_ratio=max(ratios),
                checker_outcomes={name:dict(d) for name,d in counts.items()},
                literal_name_hits_by_document=dict(leaked.most_common()))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manuscript",type=Path)
    p.add_argument("--output",type=Path,default=Path(__file__).resolve().with_name("retained_audit.json"))
    args=p.parse_args()
    src=args.manuscript/"reproduction"/"v7-design-checks"/"generation.py"
    checker=load_checker(src)
    corpus=args.manuscript/"chdg-text"
    raw_names=[r["name"] for r in json.loads((corpus/"parameters.json").read_text())]
    assert len(raw_names)==60
    leak_lists={"no_names":[],"underscored_names":[v for v in raw_names if "_" in v],"all_registry_names":raw_names}
    assert len(leak_lists["underscored_names"])==42
    audit=dict(archived_module_sha256=SOURCE_SHA256,
               audit_settings=dict(SETTINGS,min_chars=MIN_CHARS,reject_preamble=PREAMBLE),
               leak_list_sizes={k:len(v) for k,v in leak_lists.items()},corpora={})
    for label,folder in CORPORA:
        results=inspect(corpus/folder/"texts.jsonl",checker,leak_lists,raw_names)
        audit["corpora"][label]=results
        passes={k:v.get("passed",0) for k,v in results["checker_outcomes"].items()}
        print(label,results["min_chars"],results["max_chars"],results["min_word_ratio"],results["max_word_ratio"],passes)
    args.output.write_text(json.dumps(audit,indent=2)+"\n")

if __name__=="__main__":
    main()
