# Manuscript v11 reproduction archive

Start with **FIGURE_TABLE_NUMBER_MAP.md** for the script, data and aggregation behind each of the ten figures, eight numbered tables, the additional matrix in Appendix B.4, and the numerical results cited in the text. The line-level index is **provenance/NUMBERS_BY_SOURCE_LINE.csv**. The compiled manuscript and its corresponding TeX are at the root.

## Directory layout

- `reproduction/` contains every one of the 662 files in the supplied project's reproduction tree. It includes the frozen symbolic models under `reproduction/upload/`, the full-document scorer in `reproduction/v7-document-kl/`, the 24-seed sweep and score arrays, all semantic analyses, and the historical experiment directories. The supplied project pre-dates the removal of the transfer and threshold experiments; their reproduction folders are retained as requested.
- `reproduction/outputs/` contains all 327 run-output files in the supplied project. `outputs/` is a physical, byte-identical copy with the same internal paths. This makes both path conventions work after extraction on Windows, Linux or macOS. For scripts that resolve dependencies relative to `reproduction/`, use the canonical copy under that directory. The two copies do not automatically synchronise after editing.
- `outputs/r16_exp3/rerun/` includes `protocol.json`, `code/compare_trees.py`, `code/pilot_repair.py`, all modules under `code/distribution/`, and the 15 historical per-setting/per-seed result folders. The enlarged 24-seed likelihood study is separately in `reproduction/v10-exp3-bayes/` (120 score arrays).
- `chdg-text/` contains each of the three 800-document corpora with its saved tree and embeddings. `figure-data/` contains the final plotting inputs and cross-corpus fold scores. `figures/` contains the artwork. `sections/`, `main.tex` and the class/bibliography files build the supplied v11.
- `tools/` contains separately documented portable replay tools added to this delivery. `archive_tools/diagrams/` contains the Figure 3 artwork helpers. The supplied experiment directories are preserved byte for byte.
- `provenance/SHA256SUMS` covers every packaged file except the checksum list itself. From the extracted root, run `sha256sum -c provenance/SHA256SUMS` to verify the files.

## Start with archived evidence

From the extracted root, use a working copy when rerunning scripts. Some historical drivers write results beside themselves, and a few use the original folder names. The table and figure map gives the relevant command and path convention. To compile the article from its rendered figures, run `sh build.sh` in a TeX Live environment.

To recalculate the five-schedule symbolic curves from the saved likelihoods:

```sh
python reproduction/v10-exp3-bayes/summarize.py --scores reproduction/v10-exp3-bayes/scores --out rebuilt/bayes
```

To regenerate one entire tree, compile the C forward recursion and exercise the scoring pathway:

```sh
PYTHONHASHSEED=0 python reproduction/v10-exp3-bayes/sweep.py --benchmark --workers 1 --out rebuilt/smoke-scores
```

To reproduce Experiment 5's published table and its comparison counts from the saved folds, and draw Figure 9:

```sh
python tools/exp5/tabulate_published.py --project . --out rebuilt/exp5-tables
python reproduction/v10-cross-corpus/plot_profiles.py figure-data/figure_9_corpora.csv rebuilt/figure9.pdf
```

To investigate sampling or refit the classifier on external raw texts, see `tools/exp5/README.md`. The six external corpus text exports and the historical general raw selection script were absent from the supplied project. The added refit code implements the documented design, uses retained paths and tasks, and indicates where exact document or fold assignment is recoverable. Original fold scores permit a direct published-result replay without those raw texts. Some older saved runs also refer to an original model workbook or duplicate generator ZIP that was not provided in the project archive; the symbolic replay notes explain the available alternatives. The package does not contain any API credentials.

## Software

The archived core numerical checks were tested with Python 3.12, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0 and Matplotlib 3.10.8. Threadpoolctl limits nested numerical threads, openpyxl reads Excel inputs, PyMuPDF operates on the author diagram, and a C99 compiler named `cc` builds the forward scorer. Scripts using the historical generation client may have further optional dependencies. Hosted inference is unnecessary for the reported experiments on archived texts or for rebuilding the paper.
