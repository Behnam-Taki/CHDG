# Hierarchical parametric text generator

Run (Docker):

    docker compose up --build                              # tree + texts + Excel (resumes if interrupted)
    docker compose run --rm generator tree                 # only build output/tree.json (no API calls)
    docker compose run --rm generator generate --dry-run   # print prompts of a few leaves (no API calls)
    docker compose run --rm generator generate             # texts for the existing tree, then Excel
    docker compose run --rm generator export               # rebuild the Excel from existing results
    docker compose run --rm generator all --fresh          # discard previous texts and start over

Run (local): pip install -r requirements.txt && python main.py all

Edit `settings.py` (tree shape, scales, texts per leaf, workers, ...) and `data/parameters.json`
(the parameter registry). Outputs are written to `output/`: tree.json, texts.jsonl, dataset.xlsx, run.log.
