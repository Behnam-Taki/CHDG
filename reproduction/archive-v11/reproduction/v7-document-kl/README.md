# Full symbolic document likelihood

The experiment uses all eight archived Experiment 1 trees and exactly the 16 previously designated leaves per tree. The independent Monte Carlo panel uses 128 documents per leaf, scored under every retained leaf in the same tree. The 960 distinct leaf pairs and 128 same-leaf controls join to the existing character-classifier results on tree ID and both class paths. The Bayes and classifier samples are independent. A separate Monte Carlo panel of 128 documents per parent evaluates both children on each of the 240 retained parent–child edges.

Run from this directory with Python 3, NumPy, SciPy, pandas and a C99 compiler:

```sh
for model in 1 2 4 8 16 32 64 99
do
    python run.py --model "$model"
    python edges.py --model "$model"
done
python run.py
python edges.py
python check_sampling.py
```

The default seed is 71043. Independent NumPy SeedSequence streams are keyed to the tree, originating node and task. The original validated numerical decoder reads the saved models; no trees are regenerated. The leaf generator selects the Gaussian length component before rejection below zero. Every token has a fresh bank draw and the score sums duplicate spellings. At fixed length, POS transitions are conditional on rejecting the terminal state. Observed token strings contain lowercase ASCII letters only. The reference check parses documents sampled directly by the original corrected implementation, compares their likelihood with a separate Python forward recursion, enumerates short hidden paths and checks length-mass normalization. An independent check explicitly enumerates bank assignments and POS paths for ambiguous tokens. It also compares the simulated probability of a first-word event with its exact probability using 384 independent test documents per tree.

The raw document probabilities factor by Poisson composition, integer positive-Gaussian-mixture word count, and a POS forward likelihood. The two observed counts have a known directed KL. Subtracting the sampled count log ratio and adding its exact expectation reduces Monte Carlo error for the KL estimates. All counts use log-rate differences, including a subnormal archived rate. The Bayes comparisons use the unadjusted log likelihoods with equal priors and half credit for ties.

Each `loglik_*.npz` contains source-by-draw-by-target log likelihoods and corresponding counts and node rates. `pairs.csv` gives both directed KL estimates and their symmetric mean, Bayes and held-out character accuracies. `trees.csv` and `levels.csv` summarize within level. Monte Carlo SEs account for sharing documents across targets by aggregating scores within source and document before computing variances. The across-tree mean gives each of the eight fixed trees equal weight. `edges.csv` gives the parent-to-child results and exact two-count bounds for all retained edges. `validation_*.json` records likelihood and length-normalization checks. These are conditional results on the archived symbolic laws.
