"""Entry point: python main.py {tree|generate|export|all} [--dry-run] [--fresh]"""

from __future__ import annotations

import argparse
import logging
import sys

import settings
from config import LLMFatalError


def _setup_logging() -> None:
    settings.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stderr), logging.FileHandler(settings.LOG_FILE, encoding="utf-8")],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hierarchical parametric text generator")
    parser.add_argument("command", choices=["tree", "generate", "export", "embed", "evaluate", "audit", "all"],
                        help="tree: build tree.json only (no API); generate: texts for leaves + Excel; "
                             "export: Excel from existing results; embed: embeddings -> Qdrant -> pairwise cosine "
                             "distances; all: tree + generate + export")
    parser.add_argument("--dry-run", action="store_true", help="print prompts of a few leaves, no API calls")
    parser.add_argument("--remove", action="store_true", help="audit: move rejected texts out of texts.jsonl")
    parser.add_argument("--fresh", action="store_true", help="discard previously generated texts")
    args = parser.parse_args(argv)

    _setup_logging()
    logging.getLogger("httpx").setLevel(logging.WARNING)
    log = logging.getLogger("main")

    import pipeline  # imported late so logging is configured first

    try:
        if args.command in ("tree", "all"):
            pipeline.run_tree_stage()
        if args.command in ("generate", "all"):
            summary = pipeline.run_generate_stage(dry_run=args.dry_run, fresh=args.fresh)
            if args.dry_run:
                return 0
            pipeline.run_export_stage()
            if summary and summary.failed:
                log.error("%d texts could not be generated; rerun to retry them.", len(summary.failed))
                return 1
        if args.command == "export":
            pipeline.run_export_stage()
        if args.command == "evaluate":
            import retrieval_eval
            retrieval_eval.run()
        if args.command == "seeds":
            import multi_seed

            multi_seed.run(args.seeds or list(settings.MULTI_SEEDS))
        if args.command == "aggregate":
            import multi_seed

            multi_seed.aggregate()
        if args.command == "audit":
            pipeline.run_audit(remove=args.remove)
        if args.command == "embed":
            import embedding_stage

            embedding_stage.run()
    except LLMFatalError as exc:
        log.error("Fatal API error, run stopped: %s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
