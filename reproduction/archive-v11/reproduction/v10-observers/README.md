# Leaf-level comparison of parameter and observed distances

From the manuscript root, run the following command with Python, NumPy, pandas and SciPy installed.

```sh
OPENBLAS_NUM_THREADS=1 python reproduction/v10-observers/leaf_observers.py
```

Options `--manuscript PATH` and `--out PATH` override input and output locations. The three complete corpora, embedding archives, parameter registry and earlier geometry/proxy analysis must be in the archived manuscript layout. Existing records supply all inputs. The script validates each embedding by tree ID, text and document key, reuses the registry's component distances, checks tree structure and recovers the previously reported embedding correlations.

## Measurement

For each of the 16 leaves the archive contains 50 documents. A second observer describes a document by eight features from the archived proxy extractor: word count, mean sentence length in words, coefficient of variation of sentence length, paragraph count, mean word length in characters, punctuation density, fraction of sentences ending in a question mark and fraction of nonempty lines exhibiting structural formatting. The comparison uses no lexical identities, estimated feature weights, parameter targets or training labels. Word count, mean sentence length and paragraph count use log(1 + value). Each of the eight coordinates is standardized over the 800 documents in its corpus. For either observer, unit-normalize each document vector, subtract the corpus mean of those vectors, then unit-normalize again. Each leaf pair's distance is the mean of the 2,500 cross-document cosine distances, computed from the dot product of the two leaf mean vectors. The unit-normalized leaf centroids must not be substituted for those means.

For each parameter group, restrict to its registered coordinates and divide the weighted sum of squared component distances by that group's weight sum before taking the square root. The full metric uses the entire registry. On the 120 unordered pairs we use globally ranked distances (average ranks for ties), subtract the mean rank within each of four LCA levels and correlate the residuals. Parameter distances are rounded to ten decimals before ranking so ties match the archived analysis. Structural and embedding distances are ranked at native precision. Group associations are descriptive: coordinates can move together across the tree.

## Leaf relabeling

Let D be the within-level correlation for topic distance minus that for the full metric. Each permutation jointly relabels both endpoints of the observer matrix, keeping every distance involving each leaf together. The same map is used for both predictor correlations. We enumerate all 32,768 automorphisms of the balanced binary tree; the maps preserve every LCA level. For default 42 the primary group consists of the 512 maps also preserving the 16-vector of late-generation counts. The larger group is a sensitivity analysis for that tree. Under the reference null, relative branch orientation is exchangeable over the specified group conditional on the two observed profiles. The exact two-sided probability is the proportion of permutations at least as far from the orbit mean as the observed D (including ties). The orbit mean can be nonzero for the batch-restricted null. Holm correction covers the six primary contrast tests, two observers in each of three trees. Full- and topic-only alignment tests are also archived for transparency.

This is an alignment randomisation test. It does not test equality of two population correlations in a distribution of random trees, nor does it treat dyads or trees as independent replicates. The three trees do not estimate variation at fixed generation settings.

## Leaf influence

For each of the eight sibling clades, remove both leaves and their 100 documents, recompute observer transformations (including structural feature standardisation and both document representations' corpus means), reconstruct the 91 remaining dyads, and recompute global ranks and within-level contrasts. The minimum and maximum of these eight values are sensitivity ranges, not confidence intervals.

## Files

* `group_observer_matrix.csv` gives the within-level correlations for all six groups, the full metric and the paired topic-minus-full contrast in both observers.
* `leaf_pair_distances.csv` contains both observers' distances and all predictor distances for each of the 360 tree-specific leaf pairs.
* `leaf_permutation_tests.csv` records each observed value, orbit mean, permutation count and exact probability. `primary_null` identifies the selected permutation group; `p_holm_six` applies to the six primary contrasts only.
* `omit_sibling_clade.csv` records the estimates under each of the eight sibling-clade omissions.
