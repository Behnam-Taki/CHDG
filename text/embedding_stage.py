"""Embed the generated texts, store them in Qdrant, then compute all pairwise cosine distances."""

from __future__ import annotations

import logging
import time
import uuid
import hashlib
import numpy as np
import pandas as pd
from openai import (APIError, AuthenticationError, BadRequestError, NotFoundError, OpenAI,
                    PermissionDeniedError, UnprocessableEntityError)
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from tqdm import tqdm

import pipeline
import settings
from config import LLMFatalError
from framework import lca_level
from generation import load_completed

log = logging.getLogger(__name__)

_FATAL = (AuthenticationError, PermissionDeniedError, NotFoundError, BadRequestError, UnprocessableEntityError)


def load_items() -> tuple:
    """Texts of the current tree, ordered by leaf and sample index."""
    tree, doc, _ = pipeline.load_current_tree()
    records = load_completed(settings.TEXTS_JSONL_FILE, doc["tree_id"])
    order = {leaf.node_id: i for i, leaf in enumerate(tree.leaves())}
    recs = [r for r in records.values() if r["sample_index"] <= settings.TEXTS_PER_LEAF]
    recs.sort(key=lambda r: (order[r["node_id"]], r["sample_index"]))
    if not recs:
        raise SystemExit("No generated texts found. Run `generate` first.")
    return tree, doc["tree_id"], recs


def point_id(tree_id: str, key: str, text: str) -> str:
    """Deterministic id from model, tree, key and text hash: re-running never duplicates points, and a
    regenerated text under the same key gets a new point instead of reusing a stale embedding."""
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{settings.EMBEDDING_MODEL}|{tree_id}|{key}|{digest}"))


def embed_batch(client: OpenAI, texts: list[str]) -> list[list[float]]:
    for attempt in range(1, settings.EMBEDDING_MAX_RETRIES + 1):
        try:
            resp = client.embeddings.create(model=settings.EMBEDDING_MODEL, input=texts)
            return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]
        except _FATAL as exc:
            if isinstance(exc, BadRequestError) and len(texts) > 1:
                mid = len(texts) // 2
                log.warning("Batch of %d rejected (%s); splitting.", len(texts), exc)
                return embed_batch(client, texts[:mid]) + embed_batch(client, texts[mid:])
            raise LLMFatalError(f"Embedding API error: {exc} | text starts with: {texts[0][:120]!r}") from exc
        except APIError as exc:
            log.warning("Embedding attempt %d/%d failed: %s", attempt, settings.EMBEDDING_MAX_RETRIES, exc)
            if attempt == settings.EMBEDDING_MAX_RETRIES:
                raise
            time.sleep(settings.RETRY_BACKOFF_SECONDS * 2 ** (attempt - 1))
    raise RuntimeError("unreachable")


def _qdrant() -> QdrantClient:
    if settings.QDRANT_URL == ":memory:":
        return QdrantClient(location=":memory:")
    return QdrantClient(url=settings.QDRANT_URL)


def _chunks(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def store_embeddings(qdrant: QdrantClient, client: OpenAI, tree_id: str, recs: list[dict]) -> list[str]:
    ids = [point_id(tree_id, r["key"], r["text"]) for r in recs]
    exists: set[str] = set()
    if qdrant.collection_exists(settings.QDRANT_COLLECTION):
        for chunk in _chunks(ids, 256):
            exists.update(str(p.id) for p in qdrant.retrieve(settings.QDRANT_COLLECTION, ids=chunk,
                                                              with_payload=False, with_vectors=False))
    todo = [(i, r) for i, r in zip(ids, recs) if i not in exists]
    log.info("%d texts, %d already in Qdrant, %d to embed.", len(recs), len(exists), len(todo))
    bar = tqdm(total=len(todo), desc="embedding", unit="text")
    for batch in _chunks(todo, settings.EMBEDDING_BATCH_SIZE):
        vectors = embed_batch(client, [r["text"] for _, r in batch])
        if not qdrant.collection_exists(settings.QDRANT_COLLECTION):
            qdrant.create_collection(settings.QDRANT_COLLECTION,
                                     vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE))
        qdrant.upsert(settings.QDRANT_COLLECTION, points=[
            PointStruct(id=pid, vector=vec, payload={
                "key": r["key"], "node_id": r["node_id"], "sample_index": r["sample_index"],
                "tree_id": tree_id, "embedding_model": settings.EMBEDDING_MODEL, "text": r["text"]})
            for (pid, r), vec in zip(batch, vectors)])
        bar.update(len(batch))
    bar.close()
    return ids


def fetch_vectors(qdrant: QdrantClient, ids: list[str]) -> np.ndarray:
    by_id: dict[str, list[float]] = {}
    for chunk in _chunks(ids, 256):
        for p in qdrant.retrieve(settings.QDRANT_COLLECTION, ids=chunk, with_vectors=True, with_payload=False):
            by_id[str(p.id)] = p.vector
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise RuntimeError(f"{len(missing)} points are missing in Qdrant.")
    return np.array([by_id[i] for i in ids], dtype=float)


def pairwise_cosine(tree, recs: list[dict], vectors: np.ndarray) -> pd.DataFrame:
    n = len(recs)
    norms = np.linalg.norm(vectors, axis=1)
    rows = []
    for i in range(n):
        for j in range(i + 1, n):
            cosine_similarity = float(np.dot(vectors[i], vectors[j]) / (norms[i] * norms[j]))
            a, b = recs[i], recs[j]
            theta_d = tree.nodes[a["node_id"]].distribution.distance_to(tree.nodes[b["node_id"]].distribution)
            rows.append({
                "key_a": a["key"], "key_b": b["key"], "node_a": a["node_id"], "node_b": b["node_id"],
                "lca_level": lca_level(a["node_id"], b["node_id"]),   # equals tree depth when both texts share a leaf
                "theta_distance": theta_d,
                "cosine_similarity": cosine_similarity,
                "cosine_distance": 1.0 - cosine_similarity,
            })
    return pd.DataFrame(rows)


def run() -> pd.DataFrame:
    if not settings.LLM_API_KEY:
        raise SystemExit("LLM_API_KEY is not set (put it in .env).")
    tree, tree_id, recs = load_items()
    client = OpenAI(api_key=settings.LLM_API_KEY, base_url=settings.LLM_BASE_URL)
    qdrant = _qdrant()
    ids = store_embeddings(qdrant, client, tree_id, recs)
    vectors = fetch_vectors(qdrant, ids)
    log.info("Loaded %d vectors of dimension %d from Qdrant.", *vectors.shape)


    pairs = pairwise_cosine(tree, recs, vectors)
    summary = (pairs.groupby("lca_level")[["cosine_distance", "theta_distance"]]
               .agg(["count", "mean", "std", "min", "max"]))
    summary.columns = ["_".join(c) for c in summary.columns]
    summary = summary.reset_index()
    settings.PAIRWISE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(settings.PAIRWISE_FILE, engine="openpyxl") as writer:
        pairs.to_excel(writer, sheet_name="pairs", index=False)
        summary.to_excel(writer, sheet_name="summary_by_lca_level", index=False)
    log.info("%d pairs written to %s", len(pairs), settings.PAIRWISE_FILE)
    log.info("Mean cosine distance by LCA level:\n%s",
             summary[["lca_level", "cosine_distance_mean"]].to_string(index=False))
    return pairs
