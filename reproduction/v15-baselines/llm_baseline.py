"""In-context (few-shot) LLM baseline on the sibling tasks of the three CHDG-Text corpora. Commands: plan, collect, analyse.

Design (fixed in `plan`, seed 20261206):
  * For each corpus and each of its 8 sibling pairs, K texts per leaf are drawn as labelled examples; every other
    text of the two leaves is a test item (with 50 texts per leaf and K=4: 92 test items per pair, 2,208 in all).
  * Each request shows the 2K examples in random order under the neutral labels A and B (which leaf is A is a
    fair coin per pair) and asks which group one new text belongs to. The model answers with one letter.
  * Analysis: accuracy per pair and per corpus (unparsable answers count as wrong and are reported), with an exact
    binomial 95% interval per corpus.

The model is reached through any OpenAI-compatible endpoint (AvalAI, OpenAI, OpenRouter ...):
  LLM_BASE_URL   e.g. https://api.avalai.ir/v1
  LLM_API_KEY    your key (read from the environment only; never written to disk)
  BASELINE_MODEL e.g. gpt-5-mini
  BASELINE_API   chat (default, POST /chat/completions) or responses (POST /responses)

  python llm_baseline.py plan design default42=PATH/texts.jsonl default43=PATH/texts.jsonl configA=PATH/texts.jsonl
  python llm_baseline.py collect design --workers 4      # resumable: rerun to fill gaps
  python llm_baseline.py analyse design
"""
import argparse, json, math, os, random, re, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from corpora import leaves_and_siblings, load_texts, parse_corpus_args

SEED = 20261206
INSTRUCTIONS = ("You will see example texts from two groups, A and B. The groups differ in how their texts were "
                "written. Decide which group one new text belongs to. Answer with a single letter: A or B.")


def build_prompt(examples, test_text):
    parts = [INSTRUCTIONS, ""]
    for i, (label, text) in enumerate(examples, 1):
        parts += [f"### Example {i} (group {label})", text.strip(), ""]
    parts += ["### New text", test_text.strip(), "", "Which group does the new text belong to? Answer A or B."]
    return "\n".join(parts)


def cmd_plan(args):
    rng = random.Random(SEED)
    items = []
    for name, path in parse_corpus_args(args.corpora).items():
        rows = load_texts(path)
        leaves, pairs = leaves_and_siblings(rows)
        assert len(pairs) == 8, (name, len(pairs))
        by_leaf = {leaf: sorted([r for r in rows if r["node_id"] == leaf], key=lambda r: r["key"]) for leaf in leaves}
        for p, (a, b) in enumerate(pairs):
            label_of = {a: "A", b: "B"} if rng.random() < 0.5 else {a: "B", b: "A"}
            shots, tests = [], []
            for leaf in (a, b):
                docs = by_leaf[leaf][:]
                rng.shuffle(docs)
                shots += [(label_of[leaf], d["text"]) for d in docs[:args.k]]
                tests += [(leaf, d) for d in docs[args.k:]]
            rng.shuffle(shots)
            for leaf, d in tests:
                items.append(dict(id=f"{name}-P{p}-{d['key']}", corpus=name, pair=p, leaves=[a, b], true_leaf=leaf,
                                  answer=label_of[leaf], prompt=build_prompt(shots, d["text"])))
    rng.shuffle(items)
    out = Path(args.design); (out / "responses").mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps(dict(seed=SEED, k=args.k, items=items), indent=1))
    chars = sum(len(it["prompt"]) for it in items)
    print(f"{len(items)} requests, about {chars / 4 / 1e6:.1f}M input tokens (4 chars/token).")
    for model, price in (("gpt-5-mini", 0.25), ("gpt-5-nano", 0.05), ("gemini-2.5-flash-lite", 0.10)):
        print(f"  input cost at ${price}/M ({model} list price): ${chars / 4 / 1e6 * price:.2f} + small output cost")


def call_model(prompt, _plain=[False]):
    import urllib.request, urllib.error
    base = os.environ["LLM_BASE_URL"].rstrip("/"); key = os.environ["LLM_API_KEY"]
    model = os.environ["BASELINE_MODEL"]; style = os.environ.get("BASELINE_API", "chat")
    reasoning = model.startswith(("gpt-5", "o1", "o3", "o4")) and not _plain[0]
    if style == "responses":
        body = dict(model=model, input=prompt)
        if reasoning:
            body["reasoning"] = {"effort": "minimal"}
        url = base + "/responses"
    else:
        body = dict(model=model, messages=[{"role": "user", "content": prompt}])
        if reasoning:
            body["reasoning_effort"] = "minimal"
        else:
            body.update(temperature=0, max_tokens=5)
        url = base + "/chat/completions"
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        if exc.code == 400 and reasoning:   # gateway rejects the reasoning parameter: drop it from now on
            _plain[0] = True
            return call_model(prompt)
        raise RuntimeError(f"HTTP {exc.code}: {exc.read()[:300]!r}")
    if style == "responses":
        text = "".join(c.get("text", "") for o in data.get("output", []) for c in (o.get("content") or [])
                       if isinstance(c, dict))
    else:
        text = data["choices"][0]["message"]["content"] or ""
    return text, data.get("usage", {})


def parse(answer):
    m = re.search(r"\b([AB])\b", answer.strip().upper())
    return m.group(1) if m else None


def cmd_collect(args):
    design = Path(args.design); plan = json.loads((design / "plan.json").read_text())
    todo = [it for it in plan["items"] if not (design / "responses" / f"{it['id']}.json").exists()]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(todo)} of {len(plan['items'])} requests to go; model={os.environ.get('BASELINE_MODEL')}", flush=True)

    def work(it):
        for attempt in range(4):
            try:
                text, usage = call_model(it["prompt"])
                rec = dict(id=it["id"], raw=text, parsed=parse(text), usage=usage,
                           model=os.environ["BASELINE_MODEL"], time=time.strftime("%Y-%m-%dT%H:%M:%S"))
                (design / "responses" / f"{it['id']}.json").write_text(json.dumps(rec))
                return it["id"], rec["parsed"]
            except Exception as exc:  # network or rate limit: back off and retry
                err = repr(exc)
                time.sleep(2 ** attempt * 3)
        return it["id"], f"FAILED {err[:120]}"

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for fut in as_completed([pool.submit(work, it) for it in todo]):
            done += 1; key, res = fut.result()
            if done % 50 == 0 or str(res).startswith("FAILED"):
                print(f"[{done}/{len(todo)}] {key}: {res}", flush=True)
    print("done; rerun collect to retry any failures, then analyse")


def clopper_pearson(k, n, a=0.05):
    try:
        from scipy.stats import beta
    except ImportError:  # Wilson interval when SciPy is absent
        z = 1.959964; ph = k / n; d = 1 + z * z / n
        c = (ph + z * z / (2 * n)) / d; h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
        return max(0.0, c - h), min(1.0, c + h)
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return float(lo), float(hi)


def cmd_analyse(args):
    design = Path(args.design); plan = json.loads((design / "plan.json").read_text())
    res = {}; models = set(); tokens = [0, 0]
    for it in plan["items"]:
        f = design / "responses" / f"{it['id']}.json"
        c = res.setdefault(it["corpus"], dict(n=0, correct=0, unparsed=0, missing=0, pairs={}))
        p = c["pairs"].setdefault(str(it["pair"]), [0, 0])
        if not f.exists():
            c["missing"] += 1; continue
        rec = json.loads(f.read_text()); models.add(rec.get("model"))
        u = rec.get("usage") or {}
        tokens[0] += u.get("prompt_tokens", u.get("input_tokens", 0)); tokens[1] += u.get("completion_tokens", u.get("output_tokens", 0))
        ok = rec["parsed"] == it["answer"]
        c["n"] += 1; c["correct"] += ok; c["unparsed"] += rec["parsed"] is None
        p[0] += ok; p[1] += 1
    for name, c in res.items():
        c["accuracy"] = c["correct"] / c["n"] if c["n"] else None
        c["ci95"] = clopper_pearson(c["correct"], c["n"]) if c["n"] else None
        c["pair_accuracy"] = {k: v[0] / v[1] for k, v in c["pairs"].items() if v[1]}
        c["mean_pair_accuracy"] = sum(c["pair_accuracy"].values()) / len(c["pair_accuracy"]) if c["pair_accuracy"] else None
        del c["pairs"]
        print(f"{name:10s} acc {c['accuracy']:.4f}  95% CI [{c['ci95'][0]:.3f}, {c['ci95'][1]:.3f}]  "
              f"mean over pairs {c['mean_pair_accuracy']:.4f}  n={c['n']} unparsed={c['unparsed']} missing={c['missing']}")
    out = dict(models=sorted(m for m in models if m), k=plan["k"], seed=plan["seed"], usage_tokens=dict(input=tokens[0], output=tokens[1]), corpora=res)
    (design / "analysis.json").write_text(json.dumps(out, indent=2)); print("wrote", design / "analysis.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan"); p.add_argument("design"); p.add_argument("corpora", nargs="+"); p.add_argument("--k", type=int, default=4)
    c = sub.add_parser("collect"); c.add_argument("design"); c.add_argument("--workers", type=int, default=4); c.add_argument("--limit", type=int, default=0)
    a = sub.add_parser("analyse"); a.add_argument("design")
    args = ap.parse_args()
    dict(plan=cmd_plan, collect=cmd_collect, analyse=cmd_analyse)[args.cmd](args)


if __name__ == "__main__":
    main()
