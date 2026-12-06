# Experiment 3. Full-document Bayes accuracy

The five settings form two one-dimensional sweeps with one common point. Tree seeds 91001–91024 are shared across all five settings. Every tree is a balanced binary tree of depth four. We regenerated the original three seed blocks and matched all 15 archived full-tree description hashes. Within each of all 24 blocks, the description hash of the root with its banks agrees across settings.

## Reproduce

This directory belongs in the manuscript source archive at `reproduction/v10-exp3-bayes`. Use Python with NumPy, pandas, SciPy, scikit-learn, matplotlib and a C99 compiler (`cc`). The hash check uses the same plain-text diagnostic rendering as the historical runs, regardless of the optional tabulate package. The first command rebuilds the forward scorer in temporary per-task directories. A worker caches each complete 16 × 64 × 16 log-likelihood array atomically. Use a fresh scores directory for a complete independent rerun.

```sh
cd reproduction/v10-exp3-bayes
PYTHONHASHSEED=0 python sweep.py --workers 4 --out scores-new
python summarize.py --scores scores-new --out rebuilt
```

The sampler, configuration table and compiled forward-recursion source are respectively under `../outputs/r16_exp3/rerun/code`, `../outputs/r16_exp3/rerun/protocol.json` and `../v7-document-kl`. Full path options are available. The script fixes Python's hash seed and limits numerical library threads. The discrete fallback count in this 120-tree run was 1,106 of 28,800 updates.

## Estimand and uncertainty

For each of 120 unordered distinct leaf pairs in each tree, the document law is evaluated under both candidate leaves. A document’s larger posterior class probability under the equal-prior binary task is logistic(|log p_i(x) − log p_j(x)|). Its equal-mixture expectation equals the optimal forced-choice success probability. We estimate that expectation from independent stratified samples of 64 complete documents per originating leaf. A leaf's documents are reused across its pairings. The equal-weight average over pairs within a level is then averaged over the 24 trees within each setting. Level 0 is analytically 0.5. The separate hard-decision estimator in the outputs gives ties half credit.

The confidence intervals shown in the figure are pointwise percentile intervals for the mean, obtained from 20,000 shared bootstrap resamples of the 24 seed blocks. Contrasts are taken within each block before resampling. The between-block variability includes finite-document simulation. These intervals describe uncertainty about a mean over simulated trees. The per-tree standard deviation, range and Monte Carlo standard error are available for comparison. The simulation error from finite documents, conditional on the 24 trees, was at most 0.087 percentage points for a plotted mean.

## Files

- `summary.csv` contains each plotted mean, its bounds and seed dispersion.
- `paired_contrasts.csv` contains the contrasts and directions by seed.
- `trees.csv` and `pairs.csv.gz` contain the 120 tree profiles and 14,400 distinct pair tasks, including both posterior-confidence and hard-decision estimates.
- `validation.csv` contains separate native-sampler likelihood checks, brute-force hidden-path checks and length-mass checks, hashes and categorical fallback counts for every tree.
- `scores/` holds all 120 full-precision log-likelihood arrays, with dimensions source leaf × document × candidate leaf.
- `exp3_bayes.pdf` is Figure 6.

Two independent runs produced bitwise-identical score arrays in this environment. A separate scaled Python forward calculation on a native sampled document from every tree agreed with the compiled scorer to within 2.2 × 10⁻¹¹ log-likelihood units. The maximum residual for a short prefix checked by summing all POS paths was 3.6 × 10⁻¹⁵. The largest sentence-length mass residual was 4.5 × 10⁻¹⁶.
