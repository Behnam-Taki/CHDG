# Experiment 2. Symbolic documents on four empirical taxonomies

The four main panels concern newly generated symbolic documents. Amazon Reviews, DBpedia, Web of Science and SciHTC provide retained label paths. Observed reviews, descriptions and abstracts belong to the separate real-corpus comparison.

## View and reproduce

`exp2_taxonomies.pdf` is the manuscript figure. `exp2_taxonomies.csv` records every plotted coordinate, the number of eligible and sampled pairs, and integer correct-decision counts for all three tree seeds. `exp2_taxonomies_by_tree.csv` separates the tree means. The main figure uses only the held-out document decisions.

The command below verifies trial coverage, integer classification results, the fixed pair selection, same-seed root fingerprints and one native-estimator equivalence check per tree, and then redraws both figure formats from the completed runs.

```bash
python outputs/r16_exp2/plot_taxonomy.py
```

To repeat document generation, keep the supplied `outputs/r16_exp2`, `outputs/rev14_exp2` and `outputs/exp1_revision_runs` directories in the same relative positions. Install NumPy, SciPy, scikit-learn, pandas and matplotlib. The reference run used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. Use a copy to preserve the source outputs.

```bash
export PYTHONHASHSEED=0
python outputs/r16_exp2/run_taxonomy_text.py --choose-pairs
for seed in 91401 91402 91403; do
    for corpus in amazon dbpedia wos scihtc; do
        python outputs/r16_exp2/run_taxonomy_text.py "$corpus" "$seed"
    done
done
python outputs/r16_exp2/plot_taxonomy.py
```

The three seeds construct symbolic trees with the same root and lexical inventories within each seed across topologies. The panel order and all sampling decisions appear in `protocol.json`. The eight within-level pairs or control leaves per topology were fixed before classifier evaluation, sampled without replacement and reused across all three seeds. Collections were drawn only for the sampled tasks, each of which used 160 training and 40 test documents split equally between the two collections. Distinct tasks may reuse a leaf and its documents. Every pair retained the same train/test role of a document. The 384 reported scores describe these selected comparisons. An actual same-leaf control is evaluated, so its empirical accuracy can differ from 0.5. At positive levels, two leaves' first different component along their full class paths determines the LCA level.

`runs/` contains correct-decision counts for every task, seeds and SHA-256 fingerprints for every collection, and per-run audit records. `run_taxonomy_text.py` rebuilds each empirical-prefix topology, checks all leaf path names and both leaf-specific count rates against the original transfer experiment, and checks the shared root/lexical-bank hash. For one distinct-class pair per tree, it verifies exact agreement of held-out and training feature matrices with the original feature extractor and checks the resulting accuracy and log loss.

## Supplementary count calculation

`supplementary_count_observer.csv` records the population-optimal accuracy using only two generated counts (paragraphs and total sentences). It covers every unordered distinct-leaf pair in all twelve trees. This secondary calculation is on a different observation space from the main full-document classifiers. Its same-leaf control equals 0.5 analytically. To reconstruct and check that secondary summary, run the following command with the supplied compressed pair records in `outputs/rev14_exp2`.

```bash
python outputs/r16_exp2/check_count_observer.py
```
