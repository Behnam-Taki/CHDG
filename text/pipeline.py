"""Stage orchestration: tree construction, text generation, export."""

from __future__ import annotations

import logging
import time

import numpy as np
from collections import Counter
import llm_client
import settings
from framework import Tree, TreeBuilder, TreeBuildError
from generation import GenerationSummary, check_text, load_completed, preview_prompts, run_generation, target_words
from export import export_excel, export_meta
from parameters import ParameterSpace, SpaceConfig
from prompting import NuisanceSampler
from text_distribution import KernelConfig, TextDistribution
from tree_io import load_tree, save_tree
from validation import validate_tree

log = logging.getLogger(__name__)


def settings_snapshot() -> dict:
    snap = {}
    for k in dir(settings):
        if k.isupper() and k not in ("LLM_API_KEY", "CURSOR_API_KEY"):
            v = getattr(settings, k)
            snap[k] = v if isinstance(v, (int, float, bool, str)) else str(v)
    return snap


def build_space() -> ParameterSpace:
    return ParameterSpace.from_file(settings.PARAMETERS_FILE, SpaceConfig.from_settings(settings))


def _validate(tree: Tree):
    return validate_tree(tree, tolerance=settings.DISTANCE_TOLERANCE,
                         min_sibling_ratio=settings.MIN_SIBLING_DISTANCE_RATIO,
                         max_violation_rate=settings.LCA_MAX_VIOLATION_RATE)


def run_tree_stage() -> Tree:
    space = build_space()
    kernel = KernelConfig.from_settings(settings)
    builder = TreeBuilder(
        TextDistribution, depth=settings.TREE_DEPTH, branching=settings.BRANCHING_FACTOR,
        root_scale=settings.ROOT_SCALE, decay_factor=settings.SCALE_DECAY_FACTOR,
        distance_tolerance=settings.DISTANCE_TOLERANCE, min_sibling_ratio=settings.MIN_SIBLING_DISTANCE_RATIO,
        max_attempts=settings.MAX_DERIVE_ATTEMPTS)
    log.info("Parameter space: %d parameters, scales per level: %s", len(space.specs),
             [round(s, 5) for s in builder.scales()])

    best = None
    history = []
    for attempt in range(1, settings.TREE_BUILD_RETRIES + 1):
        rng = np.random.default_rng([settings.RANDOM_SEED, attempt])
        t0 = time.time()
        try:
            tree = builder.build(rng, space=space, kernel=kernel)
        except TreeBuildError as exc:
            log.warning("Build attempt %d failed: %s", attempt, exc)
            history.append({"attempt": attempt, "error": str(exc)})
            continue
        report = _validate(tree)
        history.append({"attempt": attempt, "lca_violation_rate": report.lca_violation_rate})
        log.info("Build attempt %d: LCA violation rate %.4f (%.1fs)", attempt, report.lca_violation_rate,
                 time.time() - t0)
        if best is None or report.lca_violation_rate < best[2].lca_violation_rate:
            best = (attempt, tree, report)
        if report.lca_violation_rate <= settings.LCA_MAX_VIOLATION_RATE:
            break
    if best is None:
        raise TreeBuildError("All tree build attempts failed; see warnings above.")

    attempt, tree, report = best
    if not report.passed:
        failed = [c for c in report.checks if not c["passed"]]
        log.warning("Best tree still fails checks: %s", failed)
    log.info("Worst-case LCA guarantee holds: %s (empirical violation rate: %.4f)",
             report.worst_case_guarantee, report.lca_violation_rate)
    meta = {"seed": settings.RANDOM_SEED, "attempt": attempt, "attempt_history": history,
            "validation": report.summary()}
    tree_id = save_tree(tree, space, settings.TREE_FILE, meta)
    log.info("Tree %s saved to %s (%d nodes, %d leaves).", tree_id, settings.TREE_FILE, len(tree.nodes),
             len(tree.leaves()))
    return tree


def load_current_tree() -> tuple[Tree, dict, ParameterSpace]:
    space = build_space()
    kernel = KernelConfig.from_settings(settings)
    tree, doc = load_tree(settings.TREE_FILE, space, lambda t: TextDistribution.from_json(space, kernel, t))
    return tree, doc, space


def _sampler() -> NuisanceSampler:
    return NuisanceSampler.from_files(settings.PERSONAS_FILE, settings.SEED_WORDS_FILE, settings.SEED_WORD_COUNT)


def run_generate_stage(*, dry_run: bool = False, fresh: bool = False) -> GenerationSummary | None:
    tree, doc, space = load_current_tree()
    sampler = _sampler()
    if dry_run:
        preview_prompts(tree, sampler, seed=settings.RANDOM_SEED, n_leaves=settings.DRY_RUN_LEAVES,
                        n_samples=settings.DRY_RUN_SAMPLES_PER_LEAF)
        return None
    provider = settings.LLM_PROVIDER
    if provider not in ("cursor", "avalai"):
        raise SystemExit(f"Unknown LLM_PROVIDER {provider!r} (use 'cursor' or 'avalai').")
    key = settings.CURSOR_API_KEY if provider == "cursor" else settings.LLM_API_KEY
    if not key:
        raise SystemExit(f"No API key for provider {provider!r}: set "
                         f"{'CURSOR_API_KEY' if provider == 'cursor' else 'LLM_API_KEY'} in .env.")
    if provider == "cursor":
        model_info = {"model": settings.CURSOR_MODEL, "provider": "cursor", "effort": settings.CURSOR_EFFORT,
                      "fast": settings.CURSOR_FAST}
    else:
        model_info = {"model": settings.LLM_MODEL, "provider": settings.LLM_BASE_URL}
    log.info("Generating with provider=%s model=%s", provider, model_info["model"])

    if fresh and settings.TEXTS_JSONL_FILE.exists():
        settings.TEXTS_JSONL_FILE.unlink()
        log.info("Removed %s (--fresh).", settings.TEXTS_JSONL_FILE)
    existing = load_completed(settings.TEXTS_JSONL_FILE, doc["tree_id"])
    if existing:
        by_model = Counter((r.get("provider", "unknown"), r.get("model", "unknown")) for r in existing.values())
        log.info("Texts already on disk (provider, model): %s", dict(by_model))
        if len(by_model) > 1 or model_info["model"] not in {m for _, m in by_model}:
            log.warning("New texts come from a different model than some existing ones; the dataset will mix models.")
    leak_names = [s.name.lower() for s in space.specs if "_" in s.name] if settings.REJECT_PARAMETER_LEAK else []
    summary = run_generation(
        tree, doc["tree_id"], sampler, llm_client.complete, jsonl_path=settings.TEXTS_JSONL_FILE,
        texts_per_leaf=settings.TEXTS_PER_LEAF, seed=settings.RANDOM_SEED, workers=settings.MAX_WORKERS,
        retries=settings.GENERATION_MAX_RETRIES, backoff=settings.RETRY_BACKOFF_SECONDS,
        min_chars=settings.MIN_TEXT_CHARS, reject_preamble=settings.REJECT_META_PREAMBLE, leak_names=leak_names,
        #model_info={"model": settings.LLM_MODEL, "provider": settings.LLM_BASE_URL})
        model_info = model_info)
    log.info("Generated %d new texts; %d failed after retries (they are retried on the next run).",
             summary.generated, len(summary.failed))
    return summary


def run_export_stage() -> int:
    tree, doc, space = load_current_tree()
    records = load_completed(settings.TEXTS_JSONL_FILE, doc["tree_id"])
    expected = len(tree.leaves()) * settings.TEXTS_PER_LEAF
    keep = {k: r for k, r in records.items() if r["sample_index"] <= settings.TEXTS_PER_LEAF}
    if len(keep) < expected:
        log.warning("Exporting %d of %d expected texts (run generate again to complete).", len(keep), expected)
    report = _validate(tree)
    meta = export_meta(doc, settings_snapshot(), len(keep), expected)
    export_excel(settings.EXCEL_FILE, tree=tree, space=space, records=keep, report=report, meta=meta,
                 extra_text_columns=settings.EXCEL_INCLUDE_EXTRA_TEXT_COLUMNS,
                 include_validation=settings.EXCEL_INCLUDE_VALIDATION_SHEET)
    log.info("Excel written to %s", settings.EXCEL_FILE)
    return len(keep)

def run_audit(remove: bool = False) -> int:
    """Check every stored text with the current quality rules; optionally move offenders out of texts.jsonl."""
    import json
    import os

    tree, doc, space = load_current_tree()
    records = load_completed(settings.TEXTS_JSONL_FILE, doc["tree_id"])
    leak_names = [s.name.lower() for s in space.specs if "_" in s.name] if settings.REJECT_PARAMETER_LEAK else []
    bad: dict[str, str] = {}
    for key, rec in records.items():
        dist = tree.nodes[rec["node_id"]].distribution
        problem = check_text(rec["text"], min_chars=settings.MIN_TEXT_CHARS,
                             reject_preamble=settings.REJECT_META_PREAMBLE, leak_names=leak_names,
                             target=target_words(dist))
        if problem:
            bad[key] = problem
    reasons = Counter(p.split(" ")[0] + " " + p.split(" ")[1] if " " in p else p for p in bad.values())
    by_model = Counter((records[k].get("provider", "?"), records[k].get("model", "?")) for k in bad)
    log.info("Audit: %d of %d texts violate the quality rules. By reason: %s. By model: %s",
             len(bad), len(records), dict(reasons), dict(by_model))
    for key, problem in list(bad.items())[:25]:
        log.info("  %s: %s | %s", key, problem, records[key]["text"][:80].replace("\n", " "))
    if remove and bad:
        rejected_path = settings.OUTPUT_DIR / "texts_rejected.jsonl"
        with rejected_path.open("a", encoding="utf-8") as fh:
            for key, problem in bad.items():
                fh.write(json.dumps({**records[key], "rejected_reason": problem}, ensure_ascii=False) + "\n")
        tmp = settings.TEXTS_JSONL_FILE.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for key, rec in records.items():
                if key not in bad:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.replace(tmp, settings.TEXTS_JSONL_FILE)
        log.info("Moved %d texts to %s. Run `generate` to rebuild them.", len(bad), rejected_path)
    elif bad:
        log.info("Nothing changed. Run with --remove to move these texts out of texts.jsonl.")
    return len(bad)
