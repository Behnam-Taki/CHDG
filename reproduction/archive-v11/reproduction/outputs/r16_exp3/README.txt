Experiment 3. Sensitivity to decay and initial scale
====================================================

The left panel varies the decay factor (3, 4, 5) at an initial scale of 2. The right panel varies the initial scale (0.125, 0.5, 2) at a decay factor of 3. These are the two parameter sweeps in the original manuscript. The blue solid line with filled circles shows the common setting in both panels. The plotted estimates come from the corrected symbolic generator.

The same three tree-generation seeds (91001–91003) were used at each of five settings. A seed fixes the root laws and lexical banks before the edge scales are applied. Descendant laws and generated texts can differ by setting. The nine tree records at scale 2 were carried forward from the exhaustive classification run. The six trees at the lower scales and decay 3 were generated and evaluated using the same code after these settings and seeds were specified in rerun/protocol.json. All fifteen trees contribute. Identifiers 9031 and 9032 index the two additional settings in the experiment files.

Each depth-four binary tree provided 120 distinct unordered leaf pairs and 16 independent within-leaf controls. Levels 0–4 have 16, 8, 16, 32 and 64 comparisons per tree. Each of the two collections per leaf consisted of 100 independently generated documents from that law, with the first 80 used for training and the final 20 for testing. The training and test partition for each collection was fixed across comparisons. Each pair had a separate vocabulary and logistic regression model, trained on the 160 training documents. Accuracy was scored on 40 held-out documents (20 per label). For each level we averaged over all pairs within a tree, then equally over the three trees.

Across both panels, counting the shared reference only once, the study used 15 trees, 48,000 generated documents and 2,040 binary classification fits. All pairwise training and test sets were checked for exact document overlap, with zero collisions. The finite set of trees and the reuse of leaves across pairwise tasks matter when interpreting these descriptive estimates.

Results
-------
At initial scale 2, sibling accuracy was 0.667, 0.619 and 0.543 at decay factors 3, 4 and 5. On opposite sides of the root the corresponding means were 0.906, 0.902 and 0.910. At decay 3, sibling accuracy increased from 0.526 through 0.603 to 0.667 as initial scale rose from 0.125 through 0.5 to 2. Root-split means were 0.757, 0.901 and 0.906. All five setting-level mean profiles rose at each successive level. At the smallest initial scale, seed 91002 had a decrease from 0.7203 at level 3 to 0.6719 at level 4. At scale 2 and decay 5, seed 91001 had lower accuracy for siblings than for the within-leaf control. Fourteen of the fifteen individual trees rose at every step from levels 1 to 4, thirteen from levels 0 to 4.

Using the files
---------------
experiment_3.pdf and experiment_3.png are the finished figure. experiment_3_data.csv contains five rows per setting, with the per-seed counts, means and overall plotted values. The shared setting is recorded once. To rebuild the plots and CSV, run this command from the directory containing this file:

  python plot_experiment_3.py

The plotting script recomputes each value from the integer correct counts, checks complete and duplicate-free pair coverage and agreement with the tree-level records and verifies the previously approved decay curves. The numeric records, generation and evaluation code, and settings are all in rerun/. The individual results folders contain a full record of the 136 pairwise tasks, document-pool hashes and runtime checks for each tree. To regenerate the datasets and classifier scores, use a working copy and run:

  python rerun/code/run.py
  python rerun/code/summarize.py
  python plot_experiment_3.py

The run used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, and matplotlib 3.10.8 for plotting. The launcher sets PYTHONHASHSEED=0 and fixes numerical-library threads within each tree process. The optional tabulate package was absent in the run environment and affects only printed diagnostic descriptions.

Reference caption
-----------------
Classification accuracy by LCA level across the two parameter sweeps. (a) Decay factor at fixed initial scale d0 = 2. (b) Initial scale at fixed decay factor alpha = 3. Each point averages all leaf-pair comparisons at its level within each tree and then averages across three matched generation seeds. Level 0 compares independent documents from the same leaf. The filled circles show the common reference setting in both panels.
