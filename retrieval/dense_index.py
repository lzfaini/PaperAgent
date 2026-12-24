"""Configurable BGE-M3 embedding and FAISS search."""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from retrieval.chunking import load_chunks
from retrieval.config import RetrievalConfig
from retrieval.manifest import load_manifest, validate_dense_config
from retrieval.model_versions import MODEL_REVISIONS

_models: dict[tuple[str, str, str], SentenceTransformer] = {}


def get_model(model_name: str = "BAAI/bge-m3", device: str = "cpu",
              cache_dir: Path | None = None) -> SentenceTransformer:
    key = (model_name, device, str(cache_dir or ""))
    if key not in _models:
        _models[key] = SentenceTransformer(
            model_name, device=device, cache_folder=str(cache_dir) if cache_dir else None,
            revision=MODEL_REVISIONS.get(model_name),
        )
    return _models[key]


def embed_texts(texts: list[str], batch_size: int = 16, *,
                model_name: str = "BAAI/bge-m3", device: str = "cpu",
                cache_dir: Path | None = None, random_seed: int = 42,
                show_progress: bool = False) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype="float32")
    random.seed(random_seed)
    np.random.seed(random_seed)
    try:
        import torch
        torch.manual_seed(random_seed)
    except ImportError:
        pass
    embeddings = get_model(model_name, device, cache_dir).encode(
        texts, batch_size=batch_size, normalize_embeddings=True,
        show_progress_bar=show_progress, convert_to_numpy=True,
    )
    return np.asarray(embeddings, dtype="float32")


def _text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_reusable_vectors(source_config: RetrievalConfig, target_config: RetrievalConfig) -> dict[str, np.ndarray]:
    """Load validated text-hash -> vector entries from an existing compatible dense index."""
    if os.getenv("PAPERAGENT_INCREMENTAL_INDEX", "1") == "0":
        return {}
    required = (source_config.manifest_path, source_config.dense_index_path,
                source_config.dense_ids_path, source_config.chunks_path)
    if not all(path.exists() for path in required):
        return {}
    try:
        manifest = load_manifest(source_config.manifest_path, target_config.index_version)
        validate_dense_config(manifest, target_config)
        index, ids = load_dense_index(config=source_config, validate_manifest=False)
        if index.ntotal == 0 or index.d <= 0:
            return {}
        chunks = load_chunks(source_config.chunks_path)
        text_by_id = {chunk["chunk_id"]: chunk["text"] for chunk in chunks}
        matrix = np.asarray(index.reconstruct_n(0, int(index.ntotal)), dtype="float32")
        if matrix.ndim != 2 or matrix.shape[0] != len(ids):
            return {}
    except Exception:
        return {}
    reusable: dict[str, np.ndarray] = {}
    for row_idx, cid in enumerate(ids):
        text = text_by_id.get(cid)
        if text is not None:
            reusable.setdefault(_text_digest(text), matrix[row_idx])
    extra_path = os.getenv("PAPERAGENT_VECTOR_CACHE", "").strip()
    if extra_path and Path(extra_path).is_file():
        try:
            with np.load(extra_path, allow_pickle=False) as pack:
                if str(pack["model_name"].item()) == target_config.dense_model:
                    digests = pack["digests"]
                    vecs = np.asarray(pack["vectors"], dtype="float32")
                    for idx_row, dg in enumerate(digests):
                        reusable.setdefault(str(dg), vecs[idx_row])
        except Exception:
            pass
    return reusable


def build_dense_index(chunks: list[dict] | None = None, *,
                      config: RetrievalConfig | None = None,
                      embedder=embed_texts,
                      reuse_from: RetrievalConfig | None = None,
                      cached_vectors: dict[str, np.ndarray] | None = None) -> dict:
    cfg = config or RetrievalConfig()
    chunks = chunks if chunks is not None else load_chunks(cfg.chunks_path)
    if not chunks:
        raise ValueError("cannot build dense index from an empty corpus")

    cache = dict(cached_vectors) if cached_vectors is not None else (
        load_reusable_vectors(reuse_from, cfg) if reuse_from is not None else {}
    )
    reused_rows: dict[int, np.ndarray] = {}
    missing_indices: list[int] = []
    cached_dim: int | None = None
    for idx, chunk in enumerate(chunks):
        vec = cache.get(_text_digest(chunk["text"]))
        if vec is not None and vec.ndim == 1 and vec.size > 0 and (cached_dim is None or vec.size == cached_dim):
            cached_dim = int(vec.size)
            reused_rows[idx] = vec
        else:
            missing_indices.append(idx)

    new_vectors: np.ndarray | None = None
    if missing_indices:
        new_vectors = embedder(
            [chunks[i]["text"] for i in missing_indices], batch_size=cfg.batch_size,
            model_name=cfg.dense_model, device=cfg.device, cache_dir=cfg.cache_dir,
            random_seed=cfg.random_seed, show_progress=True,
        )
        if new_vectors.ndim != 2 or new_vectors.shape[0] != len(missing_indices) or new_vectors.shape[1] == 0:
            raise ValueError("embedder returned an invalid matrix")
        if cached_dim is not None and int(new_vectors.shape[1]) != cached_dim:
            # Dimension mismatch with previous cache; fall back to full fresh encoding.
            reused_rows.clear()
            missing_indices = list(range(len(chunks)))
            new_vectors = embedder(
                [chunk["text"] for chunk in chunks], batch_size=cfg.batch_size,
                model_name=cfg.dense_model, device=cfg.device, cache_dir=cfg.cache_dir,
                random_seed=cfg.random_seed, show_progress=True,
            )
            if new_vectors.ndim != 2 or new_vectors.shape[0] != len(chunks) or new_vectors.shape[1] == 0:
                raise ValueError("embedder returned an invalid matrix")

    dim = int(new_vectors.shape[1]) if new_vectors is not None else int(cached_dim or 0)
    if dim <= 0:
        raise ValueError("embedder returned an invalid matrix")
    vectors = np.empty((len(chunks), dim), dtype="float32")
    for idx, vec in reused_rows.items():
        vectors[idx] = vec
    if new_vectors is not None:
        for pos, idx in enumerate(missing_indices):
            vectors[idx] = new_vectors[pos]

    index = faiss.IndexFlatIP(dim)
    index.add(np.ascontiguousarray(vectors, dtype="float32"))
    cfg.corpus_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(cfg.dense_index_path))
    cfg.dense_ids_path.write_text(
        json.dumps([chunk["chunk_id"] for chunk in chunks], ensure_ascii=False), encoding="utf-8"
    )
    return {
        "vectors": int(index.ntotal),
        "dimension": dim,
        "reused": len(reused_rows),
        "encoded": len(missing_indices),
    }


def load_dense_index(*, config: RetrievalConfig | None = None,
                     validate_manifest: bool = True) -> tuple[faiss.Index, list[str]]:
    cfg = config or RetrievalConfig()
    if validate_manifest:
        manifest = load_manifest(cfg.manifest_path, cfg.index_version)
        validate_dense_config(manifest, cfg)
    index = faiss.read_index(str(cfg.dense_index_path))
    ids = json.loads(cfg.dense_ids_path.read_text(encoding="utf-8"))
    if not isinstance(ids, list) or index.ntotal != len(ids):
        raise ValueError("FAISS vector count does not match chunk_ids.json")
    return index, [str(value) for value in ids]


def search_dense(query: str, top_k: int = 20, *, config: RetrievalConfig | None = None,
                 embedder=embed_texts) -> list[tuple[str, float]]:
    cfg = config or RetrievalConfig()
    query = (query or "").strip()
    if not query:
        return []
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    index, ids = load_dense_index(config=cfg)
    vector = embedder(
        [query], batch_size=cfg.batch_size, model_name=cfg.dense_model,
        device=cfg.device, cache_dir=cfg.cache_dir, random_seed=cfg.random_seed,
        show_progress=False,
    )
    scores, indices = index.search(np.asarray(vector, dtype="float32"), min(top_k, len(ids)))
    hits = [(ids[index_value], float(score)) for score, index_value in zip(scores[0], indices[0]) if index_value >= 0]
    return sorted(hits, key=lambda hit: (-hit[1], hit[0]))
