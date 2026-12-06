# Experiment 1 across the eight frozen trees

Run `python edge_audit.py` and `python aggregate_outcomes.py` from any directory. Both scripts locate their inputs relative to their own paths. Python with NumPy, pandas, SciPy, Matplotlib, and the bundled symbolic code is required. They reuse the numeric decoder in `../outputs/rev14_screen` and recover the exact binary archives checked against the hash in each original evaluation manifest. They read the eight pairs of task-level score tables from `../outputs/r18ae/results`. Neither script needs network access or a language model.

## Divergence audit

The 510 original tree edges include all 240 edges in the eight evaluated subtrees. Each row in `all_edge_components.csv.gz` is a derived component. The target uses the manifest's root scale and decay factor, the depth of the parent, and the family multiplier in the paper. KL is parent-to-child in nats. Gaussian terms refer to untruncated component normals. Categorical comparisons align the construction order of components and include the raw Markov rows, even the unused terminal row. The lexicon entries have no derivation target. The cached cumulative probabilities in the old snapshots are irrelevant to the analytic KL calculation, which uses the saved probability masses. A deviation above 10% is a descriptive cutoff. All residuals and additional summaries at 1% and 0.0001 nat are saved. Observed mismatches reveal the status of historical states, not the sequence of calls that produced them.

## Figure 4

The arithmetic mean gives each of eight stored trees equal weight. Reconstruction is summarised within each tree and level by the median of directional target MSE; averaging occurs on the original scale, before display on a logarithmic axis. Each accuracy is the mean over all scheduled leaf-pair classifiers at that tree and level. Reused leaves and texts make the pair tasks dependent. The eight configurations are a fixed historical panel. Individual traces show the observed spread without treating that panel as a random sample. The complete per-tree and per-level data are in `profiles_by_tree.csv` and `profiles_all_eight.csv`. The script writes `figures/exp1_all_eight.pdf` in the source tree.

## Figures 5 and 6

Run `python seed_figures.py` to redraw the three-seed profiles for Experiments 2 and 3. This calls both original per-task verification functions and displays the stored seed-specific measurements along with their unweighted means. The grey profiles in Figure 5 and the ticks and ranges in Figure 6 describe observed variation over three seeds. They are not estimates of population confidence intervals.
