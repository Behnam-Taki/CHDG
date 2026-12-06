# Local and transferred referral thresholds on SciHTC

## Design

This benchmark reuses the 47 leaf-disjoint sibling pairs frozen in the earlier error analysis. No leaf or test paper appears in more than one task. For each of 94 leaves the 40 papers from the original first training fold fit one binary classifier per sibling pair. Each classifier fits English word-unigram TF–IDF inside its training sample (sublinear term frequency, English stop-word list, minimum document frequency two) and logistic regression with C=10. This matches the training size and procedure used to learn the original synthetic threshold. The official SciHTC development partition supplies scores for one pooled local calibration. The official test partition is used once to evaluate all policies on exactly the same articles and classifier outputs. Each policy requires the correct parent and two candidate child labels.

## Eligibility

We use abstracts only and the original CCS path projected to its first four explicit nodes after the common root. Read the three supplied official CSV text files in their original order. In development and test, retain available nonempty, valid UTF-8 texts with one of the 94 eligible path labels. A document ID or exact stripped-abstract hash present in any earlier official split excludes that record. Exclude ambiguous cross-label hashes and repeated abstracts within a split. Official train/dev/test precedence is used even when an earlier document fell outside the task. The earlier class inventory and eligible training sample were selected in the V2 analysis, which removed cross-label duplicate abstract texts. No official dev/test document enters a fitted classifier. Across all 3,760 training, 3,258 development and 3,326 test records, the paper IDs and abstract hashes are globally unique. The development/test samples retain their observed class frequencies.

## Estimand

Each policy accepts a case when the larger estimated class probability is at least its threshold. The three thresholds are the linearly interpolated 25th percentile of (i) the 800 source CHDG-Text out-of-fold confidence scores from V2, (ii) the 3,258 scores from local validation, or (iii) the 3,326 target test scores, respectively. The third threshold is an unlabelled transductive budget benchmark; it approximates 75% automatic coverage on this batch by construction. It has no error-optimisation guarantee. The local threshold uses no target development labels for calibration. Labelled target training data are required for the classifiers. Policies share the same score ranking, so imposing an identical accepted count on identical scores resolves to the same decisions (apart from ties). The scientific comparison therefore concerns their realised review workloads and the associated errors.

Expected random referrals are matched to each policy's retained count within each sibling pair. Outcomes per 100 use the total incoming test count. Percentile uncertainty ranges for target-development minus fixed source outcomes are computed over 10,000 paired resamples of the 42 represented parent topics, preserving all papers/pairs from a sampled parent. They describe between-topic variation conditional on the chosen sample, fitted models and fixed thresholds. They do not account for refitting or for uncertainty in the development threshold. Optional reliability tables use the Brier score and frequency-weighted absolute bin gaps for the probability assigned to the second class in ten equal-width bins.

## Reproduction

Provide the directory holding the official SciHTC train/dev/test files, the previous decision-rule design directory, and its frozen leaf-disjoint pair table. For example:

    python compare_thresholds.py --scihtc /path/to/SciHTC --design /path/to/decision-rule/design --pairs /path/to/decision-rule/scihtc_disjoint_pairs.csv --out rerun
    python verify_thresholds.py --official rerun --source-decisions /path/to/decision-rule/policy_predictions.csv.gz

The output archives contain IDs and hashes and can be checked without redistributing third-party abstract text. The partition file identifies the original record/split, class and parent. The prediction file contains all real development/test scores; the summary provides the three cutoffs and all counts. The source threshold is a rounded-print-independent archived value checked against the full-precision synthetic OOF distribution by the verification script.
