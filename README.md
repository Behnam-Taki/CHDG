# CHDG: simulating class hierarchies with scheduled branch changes

Code and data for the manuscript **"Simulating class hierarchies with scheduled branch changes: separability in symbolic documents and language-model text"** (submitted to *Royal Society Open Science*, December 2026).

The framework assigns a generator state to each node of a prescribed class tree, sizes each parent-to-child change by an initial scale `d0` and a decay factor `alpha`, and samples labelled observations at the leaves. It is implemented twice:

* **Symbolic documents** (`symbolic/`): component distributions change by scheduled Kullback–Leibler targets, and the exact document likelihood gives the Bayes accuracy of every class pair.
* **CHDG-Text** (`text/`): each node holds 60 linguistic and topical settings, and a language model writes the texts of each leaf.

## Repository layout

| Folder | Contents |
|---|---|
| `symbolic/` | Symbolic generator. |
| `text/` | CHDG-Text: parameter registry, tree builder, prompting, generation, embedding and evaluation code. |
| `data/corpora/` | The three generated corpora (`default42`, `default43`, `configA`): `tree.json` (leaf states) and `texts.jsonl` (800 texts each, 50 per leaf). |
| `reproduction/archive-v11/` | Reproduction archive for Experiments 1–5: scripts, intermediate results, figure data and provenance tables. |
| `reproduction/v13-intervention/` | Paired single-setting intervention (Table 3): design, 160 requests, responses and analysis. |
| `reproduction/v15-baselines/` | Fine-tuned DistilRoBERTa and in-context `gpt-5-mini` baselines (Table 6): code, LLM requests and responses, summary results. |
| `reproduction/kappa/` | Reconstruction of the KL multipliers from the root priors (Appendix C.3, Table 10). |

The symbolic generator is derived from our earlier repository, [Synthetic-Data-Generator](https://github.com/Behnam-Taki/Synthetic-Data-Generator); the version in `symbolic/` includes the corrected observation sampler (Markov state-zero fix) used in all experiments of the paper.

## Where each figure and table comes from

`reproduction/archive-v11/FIGURE_TABLE_NUMBER_MAP.md` gives the producing script and data for every figure, table and reported number, and `reproduction/archive-v11/provenance/NUMBERS_BY_SOURCE_LINE.csv` indexes numbers in the text. That map uses the numbering of an earlier manuscript version (v11). The correspondence with the submitted manuscript is:

| Submitted manuscript | Archive map (v11) | Source |
|---|---|---|
| Figure 1 (symbolic architecture) | Figure 1 | artwork, `archive-v11/figures/` |
| Figure 2 (LCA example) | Figure 3 | `archive-v11/archive_tools/diagrams/` |
| Figure 3 (Experiment 1) | Figure 4 | `archive-v11/reproduction/v7-symbolic-audit/aggregate_outcomes.py` |
| Figure 4 (Experiment 2) | Figure 5 | `archive-v11/reproduction/v7-symbolic-audit/seed_figures.py` |
| Figure 5 (Experiment 3, Bayes accuracy) | Figure 6 | `archive-v11/reproduction/v10-exp3-bayes/` |
| Figure 6 (semantic calibration) | Figure 7 | `archive-v11/figure-data/plot_calibration.py` |
| Figure 7 (nine-corpus separability) | Figure 9 | `archive-v11/reproduction/v10-cross-corpus/` |
| Figure 8 (Gaussian KL contour, App. A.2) | Figure 2 | `archive-v11/figure-data/plot_methods.py` |
| Figure 9 (text distances, App. B.2) | Figure 8 | `archive-v11/reproduction/outputs/semantic_results/scripts/make_figures.py` |
| Figure 10 (KL vs accuracy, App. C.6) | Figure 10 | `archive-v11/reproduction/v7-design-checks/likelihood_plot.py` |
| Tables 1, 2 | Tables 1, 2 | method definitions; `text/data/parameters.json` |
| Table 3 (intervention) | new | `reproduction/v13-intervention/` |
| Table 4 (default-42 measurements) | Table 3 | see archive map |
| Table 5 (three trees) | Table 4 | see archive map |
| Table 6 (other classifier families) | new | `reproduction/v15-baselines/` |
| Table 7 (nine corpora) | Table 5 | `archive-v11/reproduction/v10-cross-corpus/` |
| Table 8 (control registry) | Table 6 | `text/data/parameters.json` |
| Table 9 (Experiment 1 by tree) | Table 7 | `archive-v11/reproduction/v7-symbolic-audit/` |
| Table 10 (KL multipliers) | new | `reproduction/kappa/` |
| Table 11 (full-document KL) | Table 8 | `archive-v11/reproduction/v7-document-kl/run.py` |

## Requirements

Python 3.11 or later with NumPy, pandas, SciPy, scikit-learn and Matplotlib; a C99 compiler (`cc`) for the document-likelihood scorer. Set `PYTHONHASHSEED=0` for the symbolic evaluators. Generating new CHDG-Text corpora requires access to a hosted language model (set credentials in your own `.env`, which is not part of this repository) and Docker Compose (`text/docker-compose.yml`). The transformer baseline needs `torch` and `transformers`.

## Notes

* Hosted language-model responses are not deterministic; the archived corpora and responses are the data analysed in the paper.
* The real corpora used in Experiment 5 (Web of Science, HTC-GEN, Amazon, DBpedia, SciHTC) are not redistributed; the manuscript cites their sources.
* Per-text predicted probabilities of the transformer baseline were not retained; `encoder_results/encoder_summary.json` holds all reported values.

## Licence

Code: MIT. Generated corpora and derived data: CC BY 4.0.
