# Predicted versus supplied parent on SciHTC

This check evaluates upstream routing on the same abstracts, using the same child classifiers under both conditions. From the 47 frozen sibling pairs used for threshold validation, select the first pair by sorted class identifiers under each distinct parent. This gives 42 parents and 84 leaves. A single word–TF–IDF logistic classifier predicts the parent. Under each parent a separate binary model selects one of its two leaves. All vectorizers and classifiers are fitted using only official training abstracts. Train size is 3,360 documents, 40 per leaf. Each of the 2,921 official test documents receives a supplied-parent decision and a decision following the predicted parent.

The archived threshold-validation manifest fixes document IDs, source rows, labels, splits and text hashes. The local operating threshold is chosen using scores from the corresponding routing condition on the official development split. The fixed synthetic threshold is 0.5473186287708581. Policies use only the predicted child's confidence for deferral; a wrongly selected parent may still yield a confident child. The `always` policy labels every case. Parent accuracy and forced leaf accuracy are unconditional. Incorrect automatic labels per 100 use all incoming cases as the denominator.

## Run the analysis

From this directory, supply the original SciHTC folder containing `train_title_abstract_keywords.csv`, `dev_title_abstract_keywords.csv` and `test_title_abstract_keywords.csv`. Use the original row order and exact abstract text. The script checks identity and text hash before model fitting. Python, NumPy, pandas, scikit-learn and threadpoolctl are required.

```sh
python run_routing.py --manifest ../threshold-validation/official_partition.csv.gz \
    --scihtc-dir /path/to/SciHTC --output rerun
```

The included `route_pairs.csv` specifies the fixed comparison. `route_predictions.csv.gz` gives validation and test predictions and confidence, including the supplied and predicted parent. `route_summary.csv` reports the resulting workload, error counts and accuracies.
