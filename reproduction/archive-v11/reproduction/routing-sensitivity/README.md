# Sensitivity of the supplied-parent and predicted-parent results to the classifier

Experiment 6 originally used word-unigram TF–IDF logistic models for both the parent gate and each binary leaf decision. This sensitivity run freezes the v3 document and class selections, then repeats both forced-choice conditions with a nonlinear support-vector classifier and a supervised feed-forward neural classifier. Each model uses exactly the same 3,360 training abstracts, 40 per leaf, and the same 2,921 test abstracts. There are 42 parents and 84 leaves. The manifest is verified using both paper IDs and exact-text SHA-256 digests. The official development data do not enter these fits. Model specifications were fixed before scoring. SciHTC had been analysed in v3, so this is a sensitivity analysis on an existing held-out sample.

## Representations and fitting

- The word-logistic comparator uses archived per-document results from the v3 experiment. Its parent and 42 local child models each fit their own unigram TF–IDF vectorizer on their own training texts. See `../parent-routing/`.
- Both new model families share a representation learned exclusively from the 3,360 training abstracts. The two components are word unigrams and bigrams (English stop words excluded) and within-word character 3–5-grams (scikit-learn `char_wb`, retaining word boundaries). Each uses a minimum document frequency of two, sublinear term frequency, smoothed inverse document frequency and L2 row normalization. Scaling each component by 1/√2 gives both equal weight. The train–train and test–train Gram matrices are obtained by averaging their component dot products.
- The support-vector classifier uses the Gaussian kernel exp(−2(1 − cosine)) on this unit-norm combined representation, equivalent to RBF gamma one. C is one. An independent classifier is fitted for the parent (one-versus-one internally) and for each pair of children. Scores are used only to choose labels.
- The neural classifier uses 128-dimensional latent semantic representations from the training Gram matrix. Taking its largest 128 eigenvectors and projecting each text onto the corresponding training right singular vectors gives truncated-SVD coordinates. Row vectors are L2-normalized. A feed-forward network includes one hidden layer of 64 hyperbolic tangent units and a logistic or softmax output, fitted with L-BFGS, L2 coefficient one, maximum 8,000 iterations and seed 4201. As with the SVM, one network chooses a parent and 42 separately fitted networks choose between the children. No pretrained language model or external text embeddings enter these analyses.
- For the supplied-parent condition, the true parent determines which child model receives the abstract. For the predicted-parent condition, the model family's own parent gate selects that child model. A wrong parent always yields a wrong leaf in this projection. On every test paper whose parent is predicted correctly, the same fitted child model gives the same leaf decision in both conditions. For this reason the supplied-parent versus routed gap counts the fraction of papers for which the child model could have identified the correct leaf given its parent but the gate selected a different one.
- New input features and estimators change together relative to the v3 baseline, so differences in level between rows cannot be attributed to architecture alone. The confidence scales differ between these model families. All rows in this comparison label every test abstract.

## Reproduce

Provide the original SciHTC `train_title_abstract_keywords.csv` and `test_title_abstract_keywords.csv` in their original row order. Run from this directory:

```sh
python run_sensitivity.py --scihtc-dir /path/to/SciHTC --output rerun
python intervals.py rerun
```

The script also reads the included threshold-validation manifest, routed-pair inventory and archived unigram logistic predictions via relative paths. `predictions.csv.gz` contains forced predictions, identifiers and hashes for all three models; no raw abstracts are redistributed. `model_comparison.csv` gives counts and accuracies. `parent_block_intervals.csv` reports 95% percentile intervals from 10,000 paired resamples of the 42 true parents, conditional on these fitted models, training texts and test cohort. All documents from a resampled parent are included together. `versions.json` documents the exact library versions.

## Equal-workload routing intervention

The original word-logistic gate was refitted on the same official training abstracts. On every test document its top-scoring parent exactly matches the v3 archived decision. The batch comparison ranks decisions by child confidence alone, parent confidence alone, or their product (a score for the assigned path). For each ranking, 2,191 of the 2,921 decisions are accepted, giving exactly 730 reviews per policy. This batch quota requires access to the incoming scores but no new labels. The larger probability among two possible children is the child score. The largest among 42 candidate parents is the parent score. The product is used only for ranking; it has not been validated as a calibrated leaf probability. Under a tie on the cutoff score, choose by ascending paper ID. The paired percentile interval for differences in automatic errors per 100 is conditional on the policies evaluated, resampling the 42 true parents 10,000 times. Policies are compared at the same original batch workload. A bootstrap sample can have a different class composition and hence a different accepted fraction when the original batch decisions are held fixed. To recompute:

```sh
python routing_budget.py --scihtc-dir /path/to/SciHTC --output rerun
```


## Numerical convergence

The neural gate fitted with hyperbolic tangent hidden units terminated after 2,232 iterations. Every primary fit terminated without an optimizer warning (`fit_audit.csv`). The pilot rectified-linear gate reached both the 2,000- and 8,000-iteration caps with the same solver. As a numerical fallback the primary fit used the differentiable hyperbolic tangent activation with the same representation, hidden-layer size, initialisation seed, regularisation and optimizer. The choice followed training convergence diagnostics. `numerical_sensitivity.csv` gives the capped results under both limits. They can be reproduced with the same script using `--activation relu --neural-max-steps 2000` or `--activation relu --neural-max-steps 8000`.
