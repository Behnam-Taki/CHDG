"""Fine-tuned transformer baseline for the three CHDG-Text corpora (16-class leaf prediction).

For each corpus: stratified five-fold cross-validation (seed 0, as fold seed 0 of the lexical models), fine-tuning
a pretrained encoder on the 640 training texts of each fold and predicting the 160 held-out texts. Reported per
corpus, on held-out predictions:
  * 16-class leaf accuracy and parent accuracy (a wrong leaf counts as correct for the parent when it is the
    sibling of the true leaf), and the share of leaf errors that fall on the sibling;
  * sibling accuracy: for the texts of each sibling pair, the share whose predicted probability is higher for
    the true leaf than for its sibling (binary decision restricted to the pair), averaged over the 8 pairs.

Usage (GPU strongly recommended; Google Colab's free T4 takes about 10-15 min for all three corpora):
  pip install torch transformers scikit-learn
  python encoder_baseline.py --model distilroberta-base --out encoder_results \
      default42=PATH/texts.jsonl default43=PATH/texts.jsonl configA=PATH/texts.jsonl
"""
import argparse, json, random, time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from corpora import leaves_and_siblings, load_texts, parent, parse_corpus_args


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def batches(n, size, shuffle, rng):
    idx = np.arange(n)
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, n, size):
        yield idx[i:i + size]


def fit_predict(args, tok, texts_tr, y_tr, texts_te, n_classes, device, fold_seed):
    set_seed(fold_seed)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=n_classes).to(device)
    enc_tr = tok(texts_tr, truncation=True, max_length=args.max_len, padding=True, return_tensors="pt")
    enc_te = tok(texts_te, truncation=True, max_length=args.max_len, padding=True, return_tensors="pt")
    y = torch.tensor(y_tr)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(texts_tr) + args.batch - 1) // args.batch)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    rng = np.random.default_rng(fold_seed)
    model.train()
    for _ in range(args.epochs):
        for b in batches(len(texts_tr), args.batch, True, rng):
            out = model(input_ids=enc_tr["input_ids"][b].to(device),
                        attention_mask=enc_tr["attention_mask"][b].to(device), labels=y[b].to(device))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
    model.eval(); probs = []
    with torch.no_grad():
        for b in batches(len(texts_te), 32, False, rng):
            logits = model(input_ids=enc_te["input_ids"][b].to(device),
                           attention_mask=enc_te["attention_mask"][b].to(device)).logits
            probs.append(torch.softmax(logits.float(), -1).cpu().numpy())
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(probs)


def evaluate(rows, leaves, pairs, probs):
    index = {leaf: i for i, leaf in enumerate(leaves)}
    y = np.array([index[r["node_id"]] for r in rows])
    pred = probs.argmax(1)
    leaf_ok = pred == y
    sib_of = {}
    for a, b in pairs:
        sib_of[a], sib_of[b] = b, a
    parent_ok = np.array([ok or parent(leaves[p]) == parent(r["node_id"]) for ok, p, r in zip(leaf_ok, pred, rows)])
    errors = ~leaf_ok
    sibling_errors = sum(leaves[p] == sib_of.get(r["node_id"]) for p, r, e in zip(pred, rows, errors) if e)
    pair_acc = []
    for a, b in pairs:
        ia, ib = index[a], index[b]
        sel = np.isin(y, [ia, ib])
        true_p = probs[sel, y[sel]]
        other = np.where(y[sel] == ia, ib, ia)
        other_p = probs[sel, other]
        pair_acc.append(float(np.mean((true_p > other_p) + 0.5 * (true_p == other_p))))
    return dict(texts=int(len(rows)), leaf_accuracy=float(leaf_ok.mean()), parent_accuracy=float(parent_ok.mean()),
                leaf_errors=int(errors.sum()), sibling_errors=int(sibling_errors),
                sibling_accuracy_mean=float(np.mean(pair_acc)), sibling_accuracy_by_pair=pair_acc)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpora", nargs="+", help="NAME=PATH/texts.jsonl")
    ap.add_argument("--model", default="distilroberta-base")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("encoder_results"))
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} model={args.model}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    summary = dict(model=args.model, max_len=args.max_len, epochs=args.epochs, batch=args.batch, lr=args.lr,
                   folds=args.folds, seed=args.seed, device=device, corpora={})
    for name, path in parse_corpus_args(args.corpora).items():
        rows = load_texts(path)
        leaves, pairs = leaves_and_siblings(rows)
        assert len(leaves) == 16 and len(pairs) == 8, (name, len(leaves), len(pairs))
        index = {leaf: i for i, leaf in enumerate(leaves)}
        y = np.array([index[r["node_id"]] for r in rows])
        texts = [r["text"] for r in rows]
        probs = np.zeros((len(rows), len(leaves)))
        start = time.time()
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        for k, (tr, te) in enumerate(skf.split(texts, y)):
            probs[te] = fit_predict(args, tok, [texts[i] for i in tr], y[tr].tolist(), [texts[i] for i in te],
                                    len(leaves), device, args.seed * 100 + k)
            print(f"{name} fold {k + 1}/{args.folds} done ({time.time() - start:.0f}s)", flush=True)
        res = evaluate(rows, leaves, pairs, probs)
        res.update(path=str(path), leaves=leaves, sibling_pairs=pairs)
        summary["corpora"][name] = res
        np.savez_compressed(args.out / f"{name}_probs.npz", probs=probs, keys=np.array([r["key"] for r in rows]),
                            leaves=np.array(leaves))
        print(f"{name}: leaf {res['leaf_accuracy']:.4f}  parent {res['parent_accuracy']:.4f}  "
              f"sibling-pair {res['sibling_accuracy_mean']:.4f}  sibling errors {res['sibling_errors']}/{res['leaf_errors']}",
              flush=True)
    (args.out / "encoder_summary.json").write_text(json.dumps(summary, indent=2))
    print("wrote", args.out / "encoder_summary.json")


if __name__ == "__main__":
    main()
