# Semantic sensitivity analyses

From this directory, run the two commands in order with Python, NumPy, pandas and SciPy.

```sh
OPENBLAS_NUM_THREADS=1 python semantic_sensitivity.py
OPENBLAS_NUM_THREADS=1 python bootstrap_geometry.py
```

## Proxy correlations

The feature definitions and feature-to-coordinate map in `proxy_features.py` reproduce those in the archived `outputs/semantic_results/scripts/s1_param_realization.py`. A registry component can map to several proxy tests. The map covers 28 of 60 registry components. The 35 varying mapped coordinates on default seed 42 represent 27 distinct registry components. For a multiple-category opening setting, the mapped value is the indicator for a question opening. The script reproduces all 35 originally reported Spearman coefficients to machine precision before testing.

For a complete depth-four binary tree, independent child exchanges at the 15 internal nodes give 32,768 leaf relabellings, including the identity. We enumerate them all and check that each preserves every pair's LCA level. This is a conditional null of exchangeability of one ranked leaf profile relative to the other under these branch exchanges. It preserves split sizes and inheritance patterns. The test statistic is the absolute Spearman coefficient across 16 leaf means. Twice the centred midranks are integers, so ties and two-sided extreme counts are computed without numerical tolerances. We count all group elements including the observed alignment. Constant feature profiles, if present, get an uninformative p-value of one. Holm correction is applied separately to each corpus's family of varying mapped coordinates. The three corpora are reported separately.

On default seed 42 we also restrict to the 512 tree automorphisms that leave each leaf's number of retained 15 November records unchanged. This addresses the measured batch imbalance under the assumed block exchangeability. Neither null randomises parameter values or generation schedules experimentally. An abundance of unchanged coordinates or changes restricted to one inherited split produces many tied test statistics. A large raw correlation can then have a large exact p-value. The outputs are `exact_proxy_tests.csv` and `exact_proxy_summary.csv`.

## Restricted parameter distances

The subset uses the 15 coordinates passing the historical unrestricted-permutation screen on seed 42. It is frozen before scoring the other two corpora. These cover 12 registry components because four coordinates belong to one topic simplex. We keep the four corresponding topic probabilities, pool the remaining probability in a single category, and compute the original angular distance once for this coarsened simplex. The opening style uses its mapped question indicator. The remaining components use their registered distances. We renormalise their original weights over the subset. For each tree, the 120 existing cross-leaf means of centred embedding distances are compared to all four predictors. Within-level correlations subtract the level means from the global midranks of each variable before calculating their correlation. The screen used to define the subset is historical and exploratory. Detection of a control by a surface proxy and correspondence with a general-purpose embedding are distinct outcomes.

The 2,000-draw percentile bootstrap resamples documents with replacement at fixed leaf sizes. It also conditions on the observed distribution of the initial and regeneration batches within each leaf of the reference tree. We start from the archived document vectors, recompute the corpus centre and unit normalisation in each draw, then recompute each of the 120 cross-leaf means and all ranks. The unit weights reproduce the published cross-leaf distances to numerical tolerance. Each draw uses the same resampled texts for all comparisons, preserving dependence among pairs that share leaves and documents. The intervals quantify document-sampling variation conditional on the trees, observed batches, and within-stratum exchangeability. They do not estimate variation across newly generated trees. See `projected_leaf_pairs.csv`, `distance_summary.csv` and `geometry_document_intervals.csv`.

## Matched leaves

The 357/500, 337/500 and 245/300 held-out decisions each represent distinct document IDs and distinct text hashes within each corpus. In each case the siblings are disjoint. The outputs also give the observed range across eligible sibling tasks. Models fitted in different folds share training records. We do not assign a pooled independent-trial interval to these proportions. See `matched_task_summary.csv`.

An exhaustive comparison of all 360 pairs checks exact equality of all 60 registered components and identifies the groups containing any differences, without inspecting accuracy. Only one pair differs within a single group. It is a sibling pair on the second default tree, for which only repetition and adjective density differ. The stored sibling classifier has one held-out prediction per document. `one_group_pairs.csv` gives the parameter values, classification count and leaf means of the repeated-bigram proxy. This is a selected observational contrast of two jointly differing settings on one tree. There are no matched nuisance draws or separate intervention on either setting.

For the one-group comparison we also restrict to the 18 nuisance personas observed in both leaves, pool the 53 corresponding predictions into persona-by-leaf cells, and give equal weight to each persona and leaf. The mean accuracy is 82.64%. No three-word nuisance tuple occurred in both leaves. This standardisation reuses fixed out-of-fold predictions and addresses only the observed composition of personas.
