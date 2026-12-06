"""Check observed word masses and draws independently of the fast scorer."""
import json
from pathlib import Path
import tempfile
import numpy as np
from scipy.special import ndtr
from run import HERE, MODELS, SCREEN, SEED, Leaf, compile_forward, load_state
from itertools import product


def check(model, f):
    tree, _ = load_state((HERE.parent/f'upload/model_#{model}').read_bytes())
    info = json.loads((SCREEN/f'results/{model}/state.json').read_text())
    node = tree.root_document_distribution
    for i in info['evaluated_leaves'][0].split('.#')[1:]:
        node = node.derivations[int(i)-1]
    banks = node.text_distribution.text_distribution.wordpos_dist_distribution
    tokens = sorted({word for bank in banks.states for dist in bank.pos_word_dists.values() for word in dist.states})
    leaf = Leaf(node, tree.pos_list, {w:i for i,w in enumerate(tokens)})
    # Select the two spellings supported by the most distinct (bank, POS) states.
    support = np.array([[sum(w in b.pos_word_dists[tag].states
                             for b in banks.states) for tag in tree.pos_list]
                        for w in tokens])
    ids = np.argsort(-support.sum(1), kind='stable')[:2]
    raw = np.array([[[weight*sum(p for w,p in zip(bank.pos_word_dists[tag].states,
                                                    bank.pos_word_dists[tag].probabilities) if w==tokens[idx])
                      for bank,weight in zip(banks.states,banks.probabilities)] for tag in tree.pos_list] for idx in ids])
    total = 0.
    for i,j in product(range(len(tree.pos_list)),repeat=2):
        for b,c in product(range(len(banks.states)),repeat=2):
            total += leaf.initial[i]*raw[0,i,b]*leaf.transition[i,j]*raw[1,j,c]
    out=np.empty(1)
    f(ids.astype(np.int32),np.array([2],dtype=np.int32),1,len(tree.pos_list),leaf.initial,leaf.transition,
      leaf.emission,leaf.singleton,leaf.singleton_logp,leaf.log_initial,leaf.log_transition,out)
    brute_error = abs(np.log(total)-out.item())
    assert brute_error < 1e-12
    # One first word per document gives independent Bernoulli observations.
    # Group roughly half the vocabulary mass by lexicographic order for power.
    chosen = np.arange(len(tokens)) < np.searchsorted((leaf.emission@leaf.initial).cumsum(), .5)
    expected = chosen @ (leaf.emission@leaf.initial)
    observations = []
    for batch in range(12):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,model,batch,719]))
        data=leaf.simulate(32,rng)
        sentence_starts=np.r_[0,data.lengths.cumsum()[:-1]]
        doc_index=np.r_[0,np.flatnonzero(np.diff(data.sentence_docs))+1]
        observations.extend(chosen[data.words[sentence_starts[doc_index]]])
    empirical=float(np.mean(observations))
    z=(empirical-expected)/np.sqrt(expected*(1-expected)/len(observations))
    assert abs(z) < 5
    return {'model':model,'explicit_bank_and_pos_log_residual':brute_error,'first_word_p':expected,
            'independent_draws':len(observations),'first_word_observed':empirical,'first_word_standardized_deviation':z}


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as td:
        f=compile_forward(td)
        report=[check(model,f) for model in MODELS]
    (HERE/'sampler_checks.json').write_text(json.dumps(report, indent=2)+'\n')
    print('Maximum enumerated log-probability error:',max(r['explicit_bank_and_pos_log_residual'] for r in report))
    print('Max. absolute standardized first-word discrepancy:',
          max(abs(r['first_word_standardized_deviation']) for r in report))
