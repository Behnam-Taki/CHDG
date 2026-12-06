"""Estimate the observable full-document KL and Bayes accuracy on the fixed Exp 1 pairs."""
import argparse
import ctypes
from dataclasses import dataclass
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import pandas as pd
from scipy.special import gammaln, log_ndtr, logsumexp
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
SCREEN = HERE.parent / 'outputs' / 'rev14_screen'
sys.path.insert(0, str(SCREEN))
from decode import load_state

DRAWS = 128
BATCH = 32
SEED = 71043
MODELS = (1, 2, 4, 8, 16, 32, 64, 99)


def count_adjustment(paragraphs, sentences, a, b, c, d):
    """Replace the sampled count log ratio with its exact mean as a control variate.

    The parent and child rates may differ by more than 308 orders of magnitude.
    Log differences avoid ever forming the rate ratio.
    """
    la, lb = np.log(a)-np.log(c), np.log(b)-np.log(d)
    sample = (paragraphs-1)*la + c-a + (sentences-paragraphs)*lb + paragraphs*(d-b)
    exact = a*la + c-a + (1+a)*(b*lb + d-b)
    return exact-sample, exact


def compile_forward(directory):
    so = Path(directory) / 'forward.so'
    subprocess.run(['cc', '-O3', '-std=c99', '-shared', '-fPIC', str(HERE/'forward.c'), '-lm', '-o', str(so)], check=True)
    f = ctypes.CDLL(str(so)).forward
    ints = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
    doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    f.argtypes = [ints, ints, ctypes.c_int, ctypes.c_int, doubles, doubles, doubles, ints,
                  doubles, doubles, doubles, doubles]
    f.restype = None
    return f


class Leaf:
    def __init__(self, node, tags, words):
        self.name = node.name
        paragraph = node.text_distribution
        sentence = paragraph.text_distribution
        self.a = node.length_dist.lam
        self.b = paragraph.length_dist.lam
        mixture = sentence.length_dist.gaussian_dist_distribution
        self.weights = mixture.probabilities
        self.mu = np.array([g.mean for g in mixture.states])
        self.sigma = np.sqrt([g.variance for g in mixture.states])
        markov = sentence.pos_markov_dist
        ids = [markov.states.index(pos) for pos in tags]
        assert len(ids) + 1 == len(markov.states) and markov.final_state_index not in ids

        def condition(categorical):
            probs = dict(zip(categorical.states, categorical.probabilities))
            p = np.array([probs.get(i, 0.) for i in ids])
            return p / p.sum()

        self.initial = condition(markov.initial_distribution)
        self.transition = np.array([condition(markov.transition_distributions[i]) for i in ids])
        self.transition_cdf = self.transition.cumsum(axis=1)
        self.transition_cdf[:, -1] = 1.
        self.emission = np.zeros((len(words), len(tags)))
        banks = sentence.wordpos_dist_distribution
        for weight, bank in zip(banks.probabilities, banks.states):
            for j, tag in enumerate(tags):
                dist = bank.pos_word_dists[tag]
                ids_word = [words[word] for word in dist.states]
                np.add.at(self.emission[:, j], ids_word, weight * dist.probabilities)
        assert np.allclose(self.emission.sum(0), 1., rtol=0, atol=1e-12)
        support = self.emission > 0
        assert support.any(1).all()
        self.singleton = np.where(support.sum(1) == 1, support.argmax(1), -1).astype(np.int32)
        self.singleton_logp = np.log(self.emission.max(1))
        self.log_initial = np.log(self.initial)
        self.log_transition = np.log(self.transition)
        self.word_ids = [np.flatnonzero(k).astype(np.int32) for k in support.T]
        self.word_cdf = [self.emission[idx,j].cumsum() for j, idx in enumerate(self.word_ids)]
        for cdf in self.word_cdf:
            cdf[-1] = 1.

    def length_logmass(self, sizes):
        # ceil(1 + X) = n for n-2 < X <= n-1. X is positive; the selected
        # mixture component is held fixed while rejecting nonpositive draws.
        n = np.asarray(sizes)[:, None]
        assert np.all(n >= 2)
        lo = (n - 2 - self.mu) / self.sigma
        hi = (n - 1 - self.mu) / self.sigma
        # Use differences of survival functions in the right tail.
        large = np.where(lo > 0, log_ndtr(-lo), log_ndtr(hi))
        small = np.where(lo > 0, log_ndtr(-hi), log_ndtr(lo))
        log_bin = large + np.log(-np.expm1(small-large))
        return logsumexp(np.log(self.weights) + log_bin - log_ndtr(self.mu/self.sigma), axis=1)

    def simulate(self, size, rng):
        paragraphs = 1 + rng.poisson(self.a, size)
        sentences = 1 + rng.poisson(self.b, paragraphs.sum())
        docs = np.repeat(np.arange(size), paragraphs)
        sentence_docs = np.repeat(docs, sentences)
        components = rng.choice(len(self.mu), p=self.weights, size=sentences.sum())
        x = rng.normal(self.mu[components], self.sigma[components])
        while (x<=0).any():
            reject = x<=0
            x[reject] = rng.normal(self.mu[components[reject]], self.sigma[components[reject]])
        lengths = np.ceil(1+x).astype(np.int32)
        starts = np.r_[0, np.cumsum(lengths, dtype=np.int64)[:-1]]
        words = np.empty(int(lengths.sum()), dtype=np.int32)
        tags = rng.choice(len(self.initial), p=self.initial, size=len(lengths))
        ids = np.arange(len(lengths))
        for t in range(int(lengths.max())):
            for pos, vocabulary in enumerate(self.word_ids):
                selected = ids[tags[ids] == pos]
                draws = rng.random(len(selected))
                words[starts[selected]+t] = vocabulary[np.searchsorted(self.word_cdf[pos], draws, side='right')]
            ids = ids[lengths[ids] > t+1]
            draws = rng.random(len(ids))
            tags[ids] = (draws[:, None] >= self.transition_cdf[tags[ids]]).sum(1)
        return Data(paragraphs, sentences, lengths, words, docs, sentence_docs)

    def score(self, data, f):
        sums = np.empty(len(data.lengths))
        f(data.words, data.lengths, len(sums), len(self.initial), self.initial, self.transition,
          self.emission, self.singleton, self.singleton_logp, self.log_initial, self.log_transition, sums)
        size = len(data.paragraphs)
        def pois(n, rate):
            return n * np.log(rate) - rate - gammaln(n+1)
        word_lengths = np.arange(2, int(data.lengths.max())+1)
        sentence_score = sums + self.length_logmass(word_lengths)[data.lengths-2]
        return (pois(data.paragraphs-1, self.a)
                + np.bincount(data.paragraph_docs, weights=pois(data.sentences-1, self.b), minlength=size)
                + np.bincount(data.sentence_docs, weights=sentence_score, minlength=size))


@dataclass
class Data:
    paragraphs: np.ndarray
    sentences: np.ndarray
    lengths: np.ndarray
    words: np.ndarray
    paragraph_docs: np.ndarray
    sentence_docs: np.ndarray


def decode_text(text, words):
    paras = text.split('\n')
    sentences = []
    tokens = []
    for paragraph in paras:
        assert paragraph.endswith('.')
        strings = paragraph[:-1].split('. ')
        sentences.append(len(strings))
        tokens.extend([s.split(' ') for s in strings])
    lengths = np.array([len(s) for s in tokens], dtype=np.int32)
    all_words = np.array([words[w] for s in tokens for w in s], dtype=np.int32)
    return Data(np.array([len(paras)]), np.array(sentences), lengths, all_words,
                np.zeros(len(paras), dtype=int), np.zeros(len(lengths), dtype=int))


def validate(node, leaf, vocabulary, f):
    # Native generator samples (including its original rejection and formatting);
    # compare C likelihood against a separate direct, scaled Python recurrence.
    text = node.generate_sample(node.name)
    d = decode_text(text, vocabulary)
    fast = leaf.score(d, f).item()
    starts = np.r_[0, d.lengths.cumsum()[:-1]]
    sentence_total = 0.
    for start, count in zip(starts, d.lengths):
        pos = leaf.initial * leaf.emission[d.words[start]]
        mass = pos.sum()
        log_prob = np.log(mass)
        pos /= mass
        for word in d.words[start+1:start+count]:
            pos = (pos @ leaf.transition) * leaf.emission[word]
            mass = pos.sum()
            log_prob += np.log(mass)
            pos /= mass
        sentence_total += log_prob
    from scipy.stats import poisson
    reference = (sentence_total + leaf.length_logmass(d.lengths).sum()
                 + poisson.logpmf(d.paragraphs-1,leaf.a).sum() + poisson.logpmf(d.sentences-1,leaf.b).sum())
    assert np.isclose(fast, reference, rtol=1e-11, atol=1e-9), (fast, reference)
    upper = max(10, int(np.ceil(np.max(leaf.mu + 14*leaf.sigma)))+2)
    length_p = np.exp(leaf.length_logmass(np.arange(2,upper+1)))
    assert abs(length_p.sum()-1.) < 1e-11
    # Brute-force hidden-path summation on a short real prefix, marginalising banks
    # token by token. This also checks the recurrence at a fixed known length.
    prefix = d.words[:min(3, d.lengths[0])]
    ss = np.arange(len(leaf.initial))
    brute = 0.
    for path in itertools.product(ss, repeat=len(prefix)):
        term = leaf.initial[path[0]] * leaf.emission[prefix[0],path[0]]
        for t in range(1,len(prefix)):
            term *= leaf.transition[path[t-1],path[t]] * leaf.emission[prefix[t],path[t]]
        brute += term
    length = np.array([len(prefix)], dtype=np.int32)
    got = np.empty(1)
    f(prefix, length, 1, len(ss), leaf.initial, leaf.transition, leaf.emission, leaf.singleton,
      leaf.singleton_logp, leaf.log_initial, leaf.log_transition, got)
    assert np.isclose(got[0], np.log(brute), atol=1e-13, rtol=1e-13)
    return dict(native_loglik_residual=float(abs(fast-reference)),
                mass_residual=float(abs(length_p.sum()-1)), brute_force_residual=float(abs(got[0]-np.log(brute))))


def experiment(model_id, f):
    info = json.loads((SCREEN/f'results/{model_id}/state.json').read_text())
    tree, _ = load_state((HERE.parent/f'upload/model_#{model_id}').read_bytes())
    nodes = []
    for path in info['evaluated_leaves']:
        node = tree.root_document_distribution
        for index in path.split('.#')[1:]:
            node = node.derivations[int(index)-1]
        assert node.name == path
        nodes.append(node)
    wordset = {word for bank in tree.wordpos_dists for dist in bank.pos_word_dists.values() for word in dist.states}
    assert all(word.isascii() and word.isalpha() and word.islower() for word in wordset)
    vocabulary = {word:i for i,word in enumerate(sorted(wordset))}
    leaves = [Leaf(node,tree.pos_list,vocabulary) for node in nodes]
    # Native generation validation is deliberately separate from the MC streams.
    np.random.seed(SEED + model_id)
    checks = []
    for idx in [0, 15]:
        checks.append(validate(nodes[idx],leaves[idx],vocabulary,f))
    scores = np.empty((len(leaves), DRAWS, len(leaves)))
    counts = np.empty((len(leaves), DRAWS, 2), dtype=np.int64)
    rates = np.array([[law.a, law.b] for law in leaves])
    for origin, leaf in enumerate(leaves):
        rng = np.random.default_rng(np.random.SeedSequence([SEED,model_id,origin]))
        for i in range(0,DRAWS,BATCH):
            size = min(BATCH,DRAWS-i)
            data = leaf.simulate(size,rng)
            counts[origin,i:i+size,0] = data.paragraphs
            counts[origin,i:i+size,1] = np.bincount(data.sentence_docs, minlength=size)
            for target, law in enumerate(leaves):
                scores[origin, i:i+size, target] = law.score(data, f)
    assert np.isfinite(scores).all()
    np.savez_compressed(HERE/f'loglik_{model_id}.npz', scores=scores, counts=counts, rates=rates)
    (HERE/f'validation_{model_id}.json').write_text(json.dumps(checks, indent=2)+'\n')
    print('Completed',model_id,flush=True)


def summarize():
    pairs = []
    levels = []
    for model in MODELS:
        frame = pd.read_csv(SCREEN/f'results/{model}/pairs.csv')
        info = json.loads((SCREEN/f'results/{model}/state.json').read_text())
        ids = {p:i for i,p in enumerate(info['evaluated_leaves'])}
        with np.load(HERE/f'loglik_{model}.npz') as cache:
            scores, counts, rates = (cache[key] for key in ['scores','counts','rates'])
        for level, block in frame.groupby('lca_level'):
            # Aggregate paired outputs on each document first, preserving the dependence
            # from scoring it against every other class at this level.
            dir_kl = {i:[] for i in ids.values()}
            decision = {i:[] for i in ids.values()}
            for r in block.itertuples():
                i,j=ids[r.a],ids[r.b]
                di=scores[i,:,i] - scores[i,:,j]
                dj=scores[j,:,j] - scores[j,:,i]
                ci=(di>0) + .5*(di==0)
                cj=(dj>0) + .5*(dj==0)
                di = di + count_adjustment(*counts[i].T, *rates[i], *rates[j])[0]
                dj = dj + count_adjustment(*counts[j].T, *rates[j], *rates[i])[0]
                def calc_se(x,y):
                    return np.sqrt((x.var(ddof=1)+y.var(ddof=1))/DRAWS)/2
                pairs.append(dict(model=model,level=level,i=r.a,j=r.b,kl_i_j=di.mean(),kl_j_i=dj.mean(),
                                  half_jeffreys=(di.mean()+dj.mean())/2, kl_mc_se=calc_se(di,dj),
                                  bayes=(ci.mean()+cj.mean())/2, bayes_mc_se=calc_se(ci,cj),
                                  classifier=r.accuracy))
                for k,ratio,is_correct in [(i,di,ci),(j,dj,cj)]:
                    dir_kl[k].append(ratio)
                    decision[k].append(is_correct)
            def pool(groups):
                by_leaf = np.array([np.mean(val,axis=0) for val in groups.values()])
                return by_leaf.mean(), np.sqrt(by_leaf.var(1,ddof=1).sum()/DRAWS)/len(groups)
            kl,ks=pool(dir_kl)
            ba,bs=pool(decision)
            levels.append(dict(model=model,level=level,half_jeffreys=kl,kl_mc_se=ks,bayes=ba,
                               bayes_mc_se=bs,classifier=block.accuracy.mean()))
    pairs=pd.DataFrame(pairs)
    levels=pd.DataFrame(levels)
    assert len(pairs[pairs.level>0])==960
    assert np.all(pairs.query('level==0').half_jeffreys==0)
    assert np.all(pairs.query('level==0').bayes==.5)
    pairs.to_csv(HERE/'pairs.csv',index=False)
    levels.to_csv(HERE/'trees.csv',index=False)
    summary=levels.groupby('level')[['half_jeffreys','bayes','classifier']].mean().copy()
    for metric in ['kl_mc_se','bayes_mc_se']:
        summary[metric]=levels.groupby('level')[metric].apply(lambda se:np.sqrt((se**2).sum())/len(se))
    summary.to_csv(HERE/'levels.csv')
    cor=[]
    for tree,sub in pairs[pairs.level>0].groupby('model'):
        cor.append(dict(model=tree,KL_vs_Bayes=spearmanr(sub.half_jeffreys,sub.bayes).statistic,
                        KL_vs_logistic=spearmanr(sub.half_jeffreys,sub.classifier).statistic))
    pd.DataFrame(cor).to_csv(HERE/'rank_correlations.csv', index=False)
    print(summary.to_string())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--model', type=int, choices=MODELS)
    args=parser.parse_args()
    if args.model is None:
        summarize()
    else:
        with tempfile.TemporaryDirectory() as tmp:
            experiment(args.model, compile_forward(tmp))
