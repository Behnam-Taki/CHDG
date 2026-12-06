# Design checks and sensitivity analyses

Run checks.py to reproduce the scale-grid comparison against orthogonal increments, production batches, directly observed length ranges, and deletion of one whole sibling family before recentering embeddings and computing AUC. The files generation.py and validation.py are historical source snapshots. Runtime settings for each hosted generation were not archived.

Run prediction_resampling.py for 10,000 document-stratified resamples of the recorded held-out predictions. In the multiclass analysis each document retains all three predictions. The script preserves reference batch counts per leaf and conditions on fitted predictions. Run likelihood_plot.py after reproducing v7-document-kl for the binned divergence versus accuracy plot. It uses separate Monte Carlo half-samples for ordering pairs and evaluating the likelihood rule.
