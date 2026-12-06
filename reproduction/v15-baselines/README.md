# v15 baselines: modern classifiers on the CHDG-Text corpora

Two baselines complement the TF-IDF and embedding classifiers of Experiment 4.

1. `encoder_baseline.py` fine-tunes a pretrained encoder (default `distilroberta-base`) for 16-class leaf
   prediction with stratified five-fold cross-validation (seed 0). It reports leaf, parent and sibling-pair
   accuracy and the share of leaf errors on the sibling. Needs `torch`, `transformers`, `scikit-learn`; a GPU
   (e.g. Google Colab T4) finishes all three corpora in about 10-15 minutes.
2. `llm_baseline.py` asks an instruction-tuned LLM to assign each held-out text of a sibling pair to one of the
   two leaves after seeing four labelled texts per leaf (2,208 requests). Uses only the Python standard library
   (SciPy optional) and any OpenAI-compatible endpoint configured by environment variables.

`corpora.py` loads `texts.jsonl` and derives leaves and sibling pairs from the node identifiers.
Both scripts take the corpora as `NAME=PATH` arguments, e.g. `default42=... default43=... configA=...`.
