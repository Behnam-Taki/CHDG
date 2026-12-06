# Experiment 5 external refits and exact Table 5 calculation

Two added utilities accompany the archived experiment code. Examples assume the current directory is the archive root. Set TOOLS to the path of this folder and use a new output directory for each external refit.

## Published figure, table and numerical checks

The archived per-task scores suffice to reproduce Figure 9 and Table 5 without external texts. The following commands use archived scripts for the figure and all three generated-text refits. The added table utility aggregates the five fold scores per task using exact decimal arithmetic.

    python reproduction/v10-cross-corpus/compare_corpora.py . --output rebuilt/chdg_replay
    python reproduction/v10-cross-corpus/plot_profiles.py rebuilt/chdg_replay/figure_9_corpora.csv rebuilt/chdg_replay/figure9.pdf
    python "$TOOLS/tabulate_published.py" --project . --out rebuilt/table5

The 3,490 tasks include 3,082 external and 408 generated-text tasks. table5.csv reports the nine manuscript rows, sibling and root percentages and across-task sample standard deviations, their difference before rounding, and the count of sibling pairs below 60%. wos_matched_pairs.csv compares the two HTC-GEN exports to real WoS on the same class pairs. All 2,040 generated-text folds were rerun and aggregate profiles checked for this handoff. For external corpora the archived Figure 9 replay reads saved scores.

## Fit the external classifiers from raw records

external_refit.py is an additional implementation of the published protocol. It reads the source corpus, selects 50 documents per archived path, preserves the pairs of paths used in the paper, fits word-unigram TF-IDF with sublinear TF, English stop words and minimum document frequency 2 separately inside each training fold, and fits logistic regression with C=10, a 1,000-iteration limit and five stratified folds. The output directory holds a selected-document manifest with source row, ID, path, position and text hash, and per-fold accuracies. The script also compares every resulting fold with its archived counterpart. A fresh fit with new document draws is a sensitivity run.

Provide CSV, TSV, JSONL (optionally gzip-compressed) or XLSX files with the actual external texts. The original third-party exports and full historical document-selection/fold assignments for all six corpora are unavailable in the project ZIP. Replacing a source with a different release, or altering row order, can change selected records.

| Condition | Supply | Path and match |
|---|---|---|
| wos | Original WoS test workbook and its abstract column | Domain code and area. The 110-path support and 300 non-control class pairs are matched to HTC-GEN. |
| htc_area | Original HTC-GEN area-based export | Same domain/area support and pairs as WoS. |
| htc_augmented | Original HTC-GEN augmented export | Same support and pairs. Each export has its own document pool. |
| amazon | Original training reviews with product identifiers | Use review text and y_Cat1, y_Cat2, y_Cat3. Select one review per product across eligible paths. |
| dbpedia | Original processed DBpedia Classes export | Three label columns and the description. There are 213 supported paths (three never occur in the archived selected tasks). The source split of this processed export is unknown. |
| scihtc_depth4 | Official training abstracts and training category file, in original order | The native reader joins on id, removes the CCS root, and uses the next four explicit category nodes. |

Examples use illustrative field names where the source header is unknown. Supply your actual column names.

    python "$TOOLS/external_refit.py" --project . --condition wos --input WoS-test.xlsx --sheet Sheet1 --text-field Abstract --path-fields Domain Area --out rebuilt/wos
    python "$TOOLS/external_refit.py" --project . --condition htc_area --input htc_area.jsonl --text-field text --path-fields domain area --out rebuilt/area
    python "$TOOLS/external_refit.py" --project . --condition htc_augmented --input htc_augmented.csv --text-field text --path-fields domain area --out rebuilt/augmented
    python "$TOOLS/external_refit.py" --project . --condition amazon --input amazon_train.csv --text-field reviewText --product-field asin --path-fields y_Cat1 y_Cat2 y_Cat3 --out rebuilt/amazon
    python "$TOOLS/external_refit.py" --project . --condition dbpedia --input dbpedia.csv --text-field text --path-fields l1 l2 l3 --out rebuilt/dbpedia
    python "$TOOLS/external_refit.py" --project . --condition scihtc_depth4 --input train_title_abstract_keywords.csv --text-field Abstract --id-field id --scihtc-labels train_ids_all_categories.csv --out rebuilt/scihtc

A flat export can alternatively store the complete path as a JSON array in one column (--path-field path). An optional JSON --domain-map supplied with --path-fields maps first-level source strings to domain codes in the archive. Supply this mapping from the dataset. If the historical path support cannot be populated, the refit stops and identifies affected paths.

**Fixed and reconstructed choices.** The path lists in reproduction/outputs/rev14_exp2/retained_paths.csv and the evaluated pairs in figure-data/experiment_5_task_folds.csv.gz are the historical design. They fix the seven WoS domains, 110 shared WoS/HTC-GEN paths, and 105 Amazon, 213 DBpedia and 151 SciHTC paths. The original sampling driver and upstream outputs/real_comparison/data/selected_external_records.csv and outputs/real_extensions/*/selected_records.csv named in the original code are absent. For rows without a historical manifest the refit uses a deterministic reservoir per class (new default seed 8481), the first admissible occurrence of a repeated ID or text, and one review per Amazon product. It shuffles same-leaf pseudo-labels within the retained 50 texts and uses the pair-ID integer suffix for the fold seed. These are reconstruction choices. The original reported overlap of 1,364 between the two 5,500-text HTC-GEN samples cannot be recalculated from external fold scores.

For the 97 SciHTC sibling tasks, reproduction/decision-rule/design/scihtc_records.csv.gz preserves the original 5,350 document selections for 107 classes with row indices, IDs, text hashes and within-class order. The native reader verifies those records and uses the fixed test-fold positions in reproduction/decision-rule/design/tasks.json. That branch rejects a mismatch in any historical sibling-task score. For remaining paths the native reader ignores ambiguous multi-path IDs, samples as above and labels the resulting scores as refits. Raw files were unavailable for this handoff. CLI checks used small synthetic examples for all six input layouts, including the native SciHTC two-file join. Raw refits of the external datasets were not verified on their historical exports.

Python dependencies: NumPy, scikit-learn, threadpoolctl and openpyxl for XLSX. The table utility requires only the standard library. The archived plotting script also uses Matplotlib.
