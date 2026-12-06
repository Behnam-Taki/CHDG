# Experiment 5 across three generated trees

All nine corpus profiles in Figure 9 and Table 5 use the same evaluation protocol. The paper uses word-unigram TF-IDF (English stop words, sublinear term frequencies, training-fold minimum document frequency 2, default smoothed IDF and L2 normalisation), logistic regression with C=10 and up to 1,000 iterations, and five stratified held-out folds for each binary comparison. One observation per task is the mean of its five scores. The standard deviations in Table 5 describe the variation across leaf pairs sharing a level. The paths, random within-leaf labels and fold seeds are the archived Experiment 5 assignments, common to the identical three generated topologies.

The replay reads the 2,400 retained texts. Only raw unigram counts are cached before splitting. Each training fold selects its own columns, fits its own IDF weights, and trains its own classifier. It performed 2,040 fits, 680 per tree. Every fold reproduced its previous score. All six external profiles were independently aggregated from archived held-out fold accuracies. Their 22 level means and standard deviations and the five default-42 summaries matched the preceding release. The combined dataset contains 3,490 tasks (37 corpus/level cells).

To reproduce, use Python with NumPy, SciPy, scikit-learn, threadpoolctl and Matplotlib. From this directory point the script at the project root containing chdg-text and reproduction:

    python compare_corpora.py ../.. --output .
    python plot_profiles.py figure_9_corpora.csv corpus_separability.pdf

The plotting script also accepts any PDF output path. The paper source uses figures/corpus_separability.pdf and the two generated data files under figure-data/. The original seven-corpus fold archive in reproduction/outputs/r18fig9 serves as the external fold source and default-42 replay reference. Real-corpus classifiers were not refitted in this revision.
