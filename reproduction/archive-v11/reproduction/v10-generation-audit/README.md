# Provenance and retained-response audit

The single uploaded generation.py and the source package's reproduction/v7-design-checks/generation.py are byte-identical (SHA-256 04aec6684c04a3f4ee094ea877ca8e68bf44d0ae2f6bf1c3d3a9e50756e0bb03). The uploaded module defines check_text, the three regexes it uses, its optional settings and the caller in _run_job. An earlier conversation describes a checker with only four rule categories. No separate four-rule source file accompanies that description in the supplied project inputs. None of the three JSONL exports records the checker revision, the active settings or the list of forbidden names. The tree IDs identify trees, not validation code snapshots.

The script executes only the archived, hash-checked review function and its three pattern definitions; it reads the archived texts and prompts locally. The following command runs with Python 3.10+ and its standard library. From this reproduction directory:

    python audit.py ../..

The report gives each input-file SHA-256, available metadata fields, dates, per-run lengths, screened counts, and name-hit counts. The limits of 30 and 12,000 characters and the target-word ratio [0.4, 2] are audit criteria. The revision and effective historical generator settings cannot be inferred merely from all retained records passing those thresholds. Word counts use Python str.split() and the target length in the saved parameter JSON embedded in each prompt. The recorded texts have already been stripped; responses before retention, including rejected attempts, are unavailable.

All 2,400 records passed the checker using the archived preamble/commentary patterns, the stated length criteria and an empty forbidden-name list. All 2,400 passed when the 42 underscored registry names were supplied. Forbidding every one of the 60 registry names as a literal substring instead flagged 241 default-42, 160 default-43 and 31 configuration-A texts. The flagged ordinary English words include “nostalgia”, “tension” and “warmth”. This sensitivity does not establish which name list was active in the historical runs. Only the first failing rule is returned by check_text. The JSON also reports document counts for each matching registry name independently.

The audit compares file identity and the observable properties of accepted responses. It does not recover pre-retention length, rejected responses or rejection rates by rule.
