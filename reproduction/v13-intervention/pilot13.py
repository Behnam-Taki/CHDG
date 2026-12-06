"""Pre-registered paired intervention on eight text controls (CHDG-Text). Commands: plan, collect, analyse.

Design (fixed before any generation, seed 20261206):
  * 8 controls with objective text proxies, 10 matched pairs each = 80 pairs = 160 stateless requests.
  * Each pair uses one leaf of the single-session default-43 tree (drawn per pair), one persona and one word triple.
    Its two requests share all 60 settings except the manipulated control (low vs high arm).
  * Pairs are shuffled across controls; an independent fair coin orders the two requests within a pair.
Analysis: for each control, high-minus-low paired differences of its pre-specified proxy; two-sided exact
randomisation test over all 2^10 within-pair swaps; Holm correction across the 8 controls. A cross-effect table
reports how every proxy moves under every manipulation (off-target changes), descriptively.
"""
import argparse, hashlib, itertools, json, os, random, re, subprocess, sys, tempfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "chdg-text"
SEED = 20261206
PAIRS_PER_CONTROL = 10
# control -> (low value, high value); scalars use the stored [0, 1] coordinate
ARMS = {
    "length_words": (0.2, 0.8),
    "ends_with_question": (False, True),
    "has_title": (False, True),
    "includes_numbers": (False, True),
    "hedging": (0.1, 0.9),
    "archaism": (0.1, 0.9),
    "question_share": (0.1, 0.9),
    "emoji_hashtag_usage": (0.1, 0.9),
}
HEDGES = {"may", "might", "perhaps", "possibly", "probably", "likely", "unlikely", "seems", "seem", "seemed",
          "appears", "appear", "apparently", "suggests", "suggest", "could", "somewhat", "arguably", "presumably",
          "maybe", "roughly", "approximately", "tends", "tend", "partly", "relatively", "fairly"}
ARCHAIC = {"thee", "thou", "thy", "thine", "hath", "doth", "dost", "hast", "shalt", "wilt", "whence", "wherefore",
           "ere", "hither", "thither", "yon", "yonder", "'tis", "tis", "nay", "aye", "betwixt", "forsooth", "oft",
           "verily", "whilst", "methinks", "hence", "thereof", "wherein", "whereupon", "naught", "anon"}
EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️]")


# ----------------------------------------------------------------- proxies (pre-specified)
def words(t): return t.split()
def sentences(t): return [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s.strip()]
def per100(count, t): return 100.0 * count / max(1, len(words(t)))
def norm(w): return re.sub(r"^[^\w']+|[^\w']+$", "", w.lower())

def p_length(t): return len(words(t))
def p_endq(t): return int(t.rstrip().rstrip("\"'”’»)]}*_").rstrip().endswith("?"))
def p_title(t):
    lines = [l.strip() for l in t.strip().splitlines() if l.strip()]
    if len(lines) < 2: return 0
    first = re.sub(r"^[#*_\s]+|[*_\s]+$", "", lines[0])
    return int(0 < len(first.split()) <= 12 and not re.search(r"[.!?,;:]$", first))
def p_numbers(t): return per100(sum(bool(re.search(r"\d", w)) for w in words(t)), t)
def p_hedge(t): return per100(sum(norm(w) in HEDGES for w in words(t)), t)
def p_archaic(t): return per100(sum(norm(w) in ARCHAIC for w in words(t)), t)
def p_qshare(t):
    s = sentences(t); return sum(x.rstrip("\"'”’)]").endswith("?") for x in s) / max(1, len(s))
def p_emoji(t): return per100(len(EMOJI.findall(t)) + len(re.findall(r"(?<!\w)#\w+", t)), t)

PROXY = {"length_words": ("word count", p_length), "ends_with_question": ("ends with '?'", p_endq),
         "has_title": ("title line present", p_title), "includes_numbers": ("digit tokens per 100 words", p_numbers),
         "hedging": ("hedge words per 100 words", p_hedge), "archaism": ("archaic words per 100 words", p_archaic),
         "question_share": ("share of sentences ending '?'", p_qshare),
         "emoji_hashtag_usage": ("emoji and hashtags per 100 words", p_emoji)}


# ----------------------------------------------------------------- io helpers
def fingerprint(text): return hashlib.sha256(text.encode("utf-8")).hexdigest()
def atomic(path, text):
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        f.write(text); tmp = Path(f.name)
    os.replace(tmp, path)
def dump(path, value): atomic(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def plan(root):
    import numpy as np
    sys.path.insert(0, str(ASSETS))
    from parameters import ParameterSpace, SpaceConfig
    from prompting import NuisanceSampler, PromptBuilder
    space = ParameterSpace.from_file(ASSETS / "parameters.json", SpaceConfig())
    sampler = NuisanceSampler.from_files(ASSETS / "personas.json", ASSETS / "seed_words.json", 3)
    builder = PromptBuilder(space)
    tree = json.loads((ASSETS / "default-43/tree.json").read_text(encoding="utf-8"))
    leaves = sorted((n for n in tree["nodes"] if n["is_leaf"]), key=lambda n: n["node_id"])
    order = random.Random(SEED)
    rng = np.random.default_rng(SEED)
    blocks = [c for c in ARMS for _ in range(PAIRS_PER_CONTROL)]
    order.shuffle(blocks)
    jobs = []
    for block, factor in enumerate(blocks, 1):
        leaf = leaves[order.randrange(len(leaves))]
        baseline = space.from_json(leaf["theta"])
        nuisance = sampler.sample(rng)
        allocation = [0, 1]; order.shuffle(allocation)
        for arm in allocation:
            theta = dict(baseline); theta[factor] = ARMS[factor][arm]
            prompt = builder.build(theta, nuisance)
            jobs.append(dict(id=f"K{len(jobs)+1:03d}", block=block, factor=factor, arm=arm, leaf=leaf["node_id"],
                             requested=space.prompt_values(theta)[factor], persona=nuisance.persona,
                             words=list(nuisance.words), sha256=fingerprint(prompt), prompt=prompt))
    assert len(jobs) == 2 * PAIRS_PER_CONTROL * len(ARMS)
    data = dict(version=1, seed=SEED, tree=tree["tree_id"], pairs_per_control=PAIRS_PER_CONTROL,
                arms={k: list(v) for k, v in ARMS.items()}, proxies={k: v[0] for k, v in PROXY.items()}, jobs=jobs)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "plan.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != json.loads(json.dumps(data)):
        raise ValueError("A different plan already exists in this directory.")
    dump(path, data)
    (root / "prompts").mkdir(exist_ok=True)
    for j in jobs: atomic(root / "prompts" / (j["id"] + ".txt"), j["prompt"])
    print(f"{len(jobs)} prompts ({len(jobs)//2} matched pairs) prepared in {root}")


def read_jobs(root):
    jobs = json.loads((root / "plan.json").read_text(encoding="utf-8"))["jobs"]
    if any(fingerprint(j["prompt"]) != j["sha256"] for j in jobs): raise ValueError("Prompt digest mismatch.")
    return jobs


def collect(root, model, runner, timeout):
    import fcntl
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".collect.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        target = root / "records"; target.mkdir(exist_ok=True)
        jobs = read_jobs(root)
        for i, job in enumerate(jobs, 1):
            dest = target / (job["id"] + ".json")
            if dest.exists():
                old = json.loads(dest.read_text(encoding="utf-8"))
                if old["sha256"] != job["sha256"] or old["model"] != model:
                    raise ValueError("Model or prompt changed across a resumed run.")
                if old["status"] == "in_flight":
                    raise ValueError(f"{job['id']}: unresolved request; inspect the provider record before continuing.")
                continue
            rec = dict(id=job["id"], sha256=job["sha256"], model=model, status="in_flight",
                       utc=datetime.now(timezone.utc).isoformat())
            dump(dest, rec)
            try:
                res = subprocess.run(runner, input=job["prompt"], text=True, encoding="utf-8",
                                     capture_output=True, timeout=timeout, check=False)
                rec.update(status="ok" if res.returncode == 0 and res.stdout.strip() else "failed",
                           returncode=res.returncode, text=res.stdout if res.returncode == 0 else "",
                           stderr_tail=res.stderr[-300:])
            except (OSError, subprocess.TimeoutExpired) as exc:
                rec.update(status="failed", failure=type(exc).__name__, text="")
            dump(dest, rec)
            print(f"[{i}/{len(jobs)}] {job['id']} {job['factor']} arm={job['arm']}: {rec['status']}", flush=True)
            if rec["status"] == "failed":
                raise SystemExit(f"{job['id']}: provider failed (recorded). Check the service, then resume.")
        print("Collection completed.")


def exact_p(diffs):
    stat = abs(sum(diffs))
    hits = sum(abs(sum(s * x for s, x in zip(signs, diffs))) >= stat - 1e-12
               for signs in itertools.product((-1, 1), repeat=len(diffs)))
    return hits / 2 ** len(diffs)


def analyse(root):
    jobs = read_jobs(root)
    texts = {}
    models = set()
    for j in jobs:
        p = root / "records" / (j["id"] + ".json")
        if not p.exists(): raise ValueError("Collection is incomplete: " + j["id"])
        r = json.loads(p.read_text(encoding="utf-8"))
        if r["sha256"] != j["sha256"]: raise ValueError("Response is linked to another prompt.")
        if r["status"] == "in_flight": raise ValueError("An outstanding request remains.")
        models.add(r["model"]); texts[j["id"]] = r["text"] if r["status"] == "ok" else None
    if len(models) != 1: raise ValueError("Multiple generation models in one study.")
    result = dict(model=models.pop(), controls={}, cross_effects={})
    for factor in ARMS:
        pairs = {}
        for j in jobs:
            if j["factor"] == factor: pairs.setdefault(j["block"], {})[j["arm"]] = texts[j["id"]]
        complete = {b: v for b, v in pairs.items() if v.get(0) is not None and v.get(1) is not None}
        failures = len(pairs) - len(complete)
        name, fn = PROXY[factor]
        diffs = [fn(v[1]) - fn(v[0]) for v in complete.values()]
        low = [fn(v[0]) for v in complete.values()]; high = [fn(v[1]) for v in complete.values()]
        e = dict(proxy=name, pairs=len(diffs), failed_pairs=failures,
                 mean_low=sum(low) / max(1, len(low)), mean_high=sum(high) / max(1, len(high)),
                 mean_difference=sum(diffs) / max(1, len(diffs)),
                 pairs_in_expected_direction=sum(d > 0 for d in diffs), ties=sum(d == 0 for d in diffs),
                 differences=diffs)
        if failures == 0 and diffs: e["p_exact_two_sided"] = exact_p(diffs)
        result["controls"][factor] = e
        # off-target: every proxy under this manipulation
        result["cross_effects"][factor] = {
            other: sum(PROXY[other][1](v[1]) - PROXY[other][1](v[0]) for v in complete.values()) / max(1, len(complete))
            for other in ARMS}
    tested = sorted((e["p_exact_two_sided"], k) for k, e in result["controls"].items() if "p_exact_two_sided" in e)
    m, running = len(tested), 0.0
    for i, (p, k) in enumerate(tested):
        running = max(running, min(1.0, (m - i) * p)); result["controls"][k]["p_holm"] = running
    dump(root / "analysis.json", result)
    print(f"{'control':22s} {'proxy':34s} {'low':>8s} {'high':>8s} {'diff':>8s} {'dir':>5s} {'p':>8s} {'Holm':>7s}")
    for k, e in result["controls"].items():
        print(f"{k:22s} {e['proxy']:34s} {e['mean_low']:8.2f} {e['mean_high']:8.2f} {e['mean_difference']:8.2f} "
              f"{e['pairs_in_expected_direction']:2d}/{e['pairs']:<2d} {e.get('p_exact_two_sided', float('nan')):8.4f} "
              f"{e.get('p_holm', float('nan')):7.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="action", required=True)
    for action in ("plan", "collect", "analyse"):
        p = sub.add_parser(action); p.add_argument("directory", type=Path)
        if action == "collect":
            p.add_argument("--model", required=True, help="Fixed provider/model/settings identifier")
            p.add_argument("--timeout", type=int, default=300)
            p.add_argument("--runner", nargs=argparse.REMAINDER, required=True)
    a = ap.parse_args()
    {"plan": lambda: plan(a.directory), "analyse": lambda: analyse(a.directory),
     "collect": lambda: collect(a.directory, a.model, a.runner, a.timeout)}[a.action]()
