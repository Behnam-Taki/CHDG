"""Text generation stage: leaves only, parallel, resumable (append-only JSONL)."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
from tqdm import tqdm

from config import LLMFatalError
import settings
from framework import Tree
from prompting import NuisanceSampler
from text_distribution import TextDistribution

log = logging.getLogger(__name__)

_META_PREAMBLE = re.compile(r"^\s*(sure|certainly|of course|here(?:'s| is| are))[^\n]{0,120}:\s*\n", re.I)


class ResumeMismatchError(RuntimeError):
    pass


@dataclass(frozen=True)
class Job:
    node_id: str
    sample_index: int

    @property
    def key(self) -> str:
        return f"{self.node_id}#{self.sample_index}"


@dataclass
class GenerationSummary:
    requested: int = 0
    already_done: int = 0
    generated: int = 0
    failed: list[str] = field(default_factory=list)


def job_rng(seed: int, node_id: str, sample_index: int) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}|{node_id}|{sample_index}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def load_completed(path: Path, tree_id: str) -> dict[str, dict]:
    done: dict[str, dict] = {}
    path = Path(path)
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                log.warning("Ignoring unreadable line %d in %s (interrupted write?).", line_no, path)
                continue
            if rec.get("tree_id") != tree_id:
                raise ResumeMismatchError(
                    f"{path} contains texts from a different tree ({rec.get('tree_id')} != {tree_id}). "
                    f"Run with --fresh to discard them, or restore the matching tree.json."
                )
            done[rec["key"]] = rec
    return done


_NARRATION_HEAD = re.compile(
    r"^\s*(I[’']ll|I will|I[’']m going to|I am going to)\b[^\n]{0,200}?"
    r"\b(count (?:the )?words|check (?:the )?word count|then (?:count|check) (?:the )?(?:words?|sentences?)\b|draft the piece)",
    re.I)
_NARRATION_TAIL = re.compile(r"\(?\b(word count|sentence count)\b[^\n]{0,40}$", re.I)


def target_words(dist) -> int | None:
    """Requested length in words, read from theta (None if the parameter is absent)."""
    spec = dist.space.by_name.get("length_words")
    return None if spec is None else int(spec.prompt_value(dist.values["length_words"]))


def check_text(text: str | None, *, min_chars: int, reject_preamble: bool, leak_names: list[str],
               target: int | None = None) -> str | None:
    if text is None or not text.strip():
        return "empty or failed response"
    if len(text.strip()) < min_chars:
        return f"text shorter than {min_chars} characters"
    if reject_preamble and _META_PREAMBLE.match(text):
        return "meta preamble before the text"
    if settings.REJECT_AGENT_NARRATION and (_NARRATION_HEAD.match(text) or _NARRATION_TAIL.search(text.strip()[-150:])):
        return "agent narration inside the text"
    if settings.MAX_TEXT_CHARS and len(text) > settings.MAX_TEXT_CHARS:
        return f"text longer than {settings.MAX_TEXT_CHARS} characters"
    if target:
        ratio = len(text.split()) / target
        if settings.MIN_LENGTH_RATIO and ratio < settings.MIN_LENGTH_RATIO:
            return f"length ratio {ratio:.2f} below {settings.MIN_LENGTH_RATIO}"
        if settings.MAX_LENGTH_RATIO and ratio > settings.MAX_LENGTH_RATIO:
            return f"length ratio {ratio:.2f} above {settings.MAX_LENGTH_RATIO}"
    lowered = text.lower()
    for name in leak_names:
        if name in lowered:
            return f"parameter name leaked: {name}"
    return None


def preview_prompts(tree: Tree, sampler: NuisanceSampler, *, seed: int, n_leaves: int, n_samples: int) -> None:
    for leaf in tree.leaves()[:n_leaves]:
        for i in range(1, n_samples + 1):
            nuisance = sampler.sample(job_rng(seed, leaf.node_id, i))
            print("=" * 100)
            print(f"NODE {leaf.node_id}   sample {i}")
            print("=" * 100)
            print(leaf.distribution.build_prompt(nuisance))


def _run_job(job: Job, dist: TextDistribution, sampler: NuisanceSampler, llm: Callable[[str], str | None],
             *, seed: int, retries: int, backoff: float, stop: threading.Event, min_chars: int,
             reject_preamble: bool, leak_names: list[str]) -> dict | None:
    nuisance = sampler.sample(job_rng(seed, job.node_id, job.sample_index))
    for attempt in range(1, retries + 1):
        if stop.is_set():
            return None
        sample = dist.generate_sample(nuisance=nuisance, llm=llm)
        problem = check_text(sample.text, min_chars=min_chars, reject_preamble=reject_preamble,
                             leak_names=leak_names, target=target_words(dist))
        if problem is None:
            return {
                "key": job.key, "node_id": job.node_id, "sample_index": job.sample_index,
                "text": sample.text.strip(), "prompt": sample.prompt,
                "seed_words": ", ".join(nuisance.words), "persona": nuisance.persona,
                "attempts": attempt,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            }
        log.warning("%s attempt %d/%d rejected: %s", job.key, attempt, retries, problem)
        if attempt < retries and stop.wait(backoff * 2 ** (attempt - 1)):
            return None
    return None


def run_generation(tree: Tree, tree_id: str, sampler: NuisanceSampler, llm: Callable[[str], str | None], *,
                   jsonl_path: Path, texts_per_leaf: int, seed: int, workers: int, retries: int,
                   backoff: float, min_chars: int, reject_preamble: bool, leak_names: list[str],
                   model_info: dict) -> GenerationSummary:
    jsonl_path = Path(jsonl_path)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_completed(jsonl_path, tree_id)
    leaves = tree.leaves()
    all_jobs = [Job(l.node_id, i) for l in leaves for i in range(1, texts_per_leaf + 1)]
    todo = [j for j in all_jobs if j.key not in done]
    summary = GenerationSummary(requested=len(all_jobs), already_done=len(all_jobs) - len(todo))
    log.info("%d texts requested, %d already done, %d to generate.", len(all_jobs), summary.already_done, len(todo))
    if not todo:
        return summary

    stop = threading.Event()
    lock = threading.Lock()
    dists = {l.node_id: l.distribution for l in leaves}
    with jsonl_path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_run_job, j, dists[j.node_id], sampler, llm, seed=seed, retries=retries, backoff=backoff,
                        stop=stop, min_chars=min_chars, reject_preamble=reject_preamble,
                        leak_names=leak_names): j
            for j in todo
        }
        bar = tqdm(total=len(todo), desc="texts", unit="text")
        try:
            for fut in as_completed(futures):
                job = futures[fut]
                try:
                    rec = fut.result()
                except LLMFatalError:
                    stop.set()
                    raise
                except Exception as exc:  # noqa: BLE001
                    log.error("%s failed with unexpected error: %s", job.key, exc)
                    rec = None
                if rec is None:
                    summary.failed.append(job.key)
                else:
                    rec.update({"tree_id": tree_id, **model_info})
                    with lock:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                    summary.generated += 1
                bar.update(1)
        finally:
            stop.set()
            for f in futures:
                f.cancel()
            bar.close()
    return summary
