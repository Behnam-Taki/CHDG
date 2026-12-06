# Selective classification between sibling labels

This experiment tests whether a rule for deferring uncertain leaf-level decisions can be set on an artificial class tree and applied unchanged to another tree or to scientific abstracts. Each task supplies the parent and a pair of candidate sibling leaves. One of those two leaves is the true label. The system either returns a leaf or withholds the leaf for review. Routing to the parent, identifying candidates and resolving deferred decisions require a separate evaluation.

## Design

The design tables freeze all eight sibling pairs on each of the three generated trees and all 97 eligible sibling pairs in the existing SciHTC depth-four comparison. Each pair contains 50 texts in each class. The two classes have the original order and the article’s original five stratified folds. The word-unigram TF–IDF vectorizer and logistic regression are trained separately on the 80 training texts in each fold. The vocabulary, inverse document frequencies and model weights are fitted anew within each corpus and task. Each item is scored by the largest predicted class probability of the model that held it out. Calibration across models was not assumed.

The primary threshold was set using the lower quartile of the 800 out-of-fold scores on the default seed-42 tree. The operating target of 75% source coverage and the secondary targets of 60% and 90% were chosen before inspecting confidence-based outcomes. Thresholds use NumPy’s linear sample-quantile method. A score equal to the threshold is accepted. The selection uses only the source score distribution and targets a review budget. Seed 42 is the development result. The three target cohorts comprise the independent seed-43 tree at the default setting, configuration A at a separate decay setting, and the depth-four projection of SciHTC. Each target has its own trained classifiers. The numerical decision threshold is transferred unchanged.

The real-corpus result comprises 9,700 held-out decisions on 5,350 unique abstracts across 107 leaves and 42 parents. Each abstract participates once per sibling alternative for its class, with 1–4 alternatives. Abstracts are globally deduplicated in the underlying reference sample, and the three synthetic corpora and the retained real abstracts share no exact text. Training and held-out documents in a single pair are disjoint. Since one abstract can appear in several class pairs, pooled results describe the finite collection of decisions. Only original SciHTC training-split documents are involved, with cross-validation performed within those data. The application requires labelled target examples to fit the leaf classifiers.

## Outcomes and random-referral comparator

Coverage is the fraction of all decisions automatically assigned to leaves. Automated accuracy is the number of correct automated leaf decisions divided by the number automated. Residual wrong leaves per 100 equals 100 times the number of incorrect automated assignments divided by all decisions, including referrals. The metric makes no assumption about the outcome of subsequent review. For a pair of 100 cases with E errors before deferral and K cases automated, uniform random retention of exactly K cases leaves K·E/100 expected wrong leaf decisions. Sum this quantity across pairs to compare random and score-based referrals at the identical workload within every pair. A pair counts as improved when the score-based policy yields fewer errors than this expectation. All counts and summaries are descriptive.

## Reproduce the analysis

The script uses Python 3, NumPy, pandas and scikit-learn. The file validation.json records numerical-library versions. Keep the design directory next to the script and supply the original retained JSONL files and SciHTC training CSV.

    python run_policy_transfer.py --default42 ../../chdg-text/texts.jsonl --default43 ../../chdg-text/default-43/texts.jsonl --cfgA ../../chdg-text/config-A/texts.jsonl --scihtc-train /path/SciHTC/train_title_abstract_keywords.csv --output rerun

The file design/scihtc_records.csv.gz supplies record identifiers, row offsets and SHA-256 hashes to reconstruct the exact SciHTC sample. The task list in design/tasks.json contains candidate pairs, fold seeds and explicit SciHTC test positions. The file design/reference_fold_scores.csv supplies the benchmark accuracy for every fold. The policy_predictions.csv.gz file contains item identifiers, source text hashes, classifier probabilities, held-out classes and primary decisions. The per-pair and summary CSVs report the primary and two secondary operating points. All 605 refitted fold scores agreed with the article’s individual fold results to within 1e-12. No convergence warning was issued.

On SciHTC, the 75% source operating point accepted 8,395 decisions and referred 1,305. Automatic leaf decisions were correct in 6,945 of the 8,395 cases. Confidence-based referrals left 1,450 wrong leaf decisions, compared to the within-pair random-referral expectation of 1,734.53. Target coverage was 86.55%. Human review costs and outcomes were not measured.

The frozen 47-pair subset is in scihtc_disjoint_pairs.csv. Recompute the check using only archived predictions from this folder with the following command.

    python audit_deferral.py policy_predictions.csv.gz scihtc_disjoint_pairs.csv 0.5473186287708581 audit_rerun

Run python plot_decisions.py to redraw Figure 10.
