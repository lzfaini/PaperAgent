from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from retrieval.chunking import build_chunks_for_paper, build_chunks_from_source
from retrieval.config import RetrievalConfig
from retrieval.corpus import load_local_corpus
from retrieval.dense_index import build_dense_index, load_dense_index, search_dense
from retrieval.manifest import build_manifest, index_status, write_manifest
from retrieval.sparse_index import (
    build_bm25_index,
    load_bm25_index,
    search_sparse,
    tokenize,
)

FIXTURE = Path(__file__).parent / "fixtures" / "corpus"


def fake_embed(texts, **_kwargs):
    rows = []
    for text in texts:
        lowered = text.lower()
        row = np.array([
            1.0 if "policy" in lowered else 0.0,
            1.0 if "value" in lowered else 0.0,
            1.0 if "安全" in text else 0.0,
        ], dtype="float32")
        if not row.any():
            row[0] = 0.1
        row /= np.linalg.norm(row)
        rows.append(row)
    return np.stack(rows)


def test_local_loader_handles_formats_empty_and_mixed_text():
    report = load_local_corpus(FIXTURE)
    assert len(report.documents) == 3
    assert report.skipped_empty == ["fixture://empty"]
    assert any("安全" in document["text"] for document in report.documents)
    assert all({"paper_id", "title", "source", "text"} <= set(document) for document in report.documents)


def test_chunk_ids_are_stable_and_metadata_is_preserved():
    meta = {"paper_id": "p1", "title": "Paper", "source": "fixture://p1"}
    text = "Abstract\n" + "policy optimization evidence. " * 20
    first = build_chunks_for_paper(meta, text, chunk_size=120, overlap=20, min_chunk_chars=20)
    second = build_chunks_for_paper(meta, text, chunk_size=120, overlap=20, min_chunk_chars=20)
    assert first == second
    assert len(first) > 1
    assert all(chunk["source"] == "fixture://p1" for chunk in first)
    assert all(chunk["chunk_id"].startswith("p1:") for chunk in first)


def test_fixture_index_round_trip_and_rebuild_status(tmp_path):
    config = RetrievalConfig(corpus_dir=tmp_path, source_dir=FIXTURE, chunk_size=140, overlap=20,
                             min_chunk_chars=10, dense_model="fixture-embedder")
    chunks, report = build_chunks_from_source(FIXTURE, config)
    assert report["documents"] == 3
    dense = build_dense_index(chunks, config=config, embedder=fake_embed)
    sparse = build_bm25_index(chunks, config=config)
    manifest = build_manifest(chunks, config)
    manifest.update({"dense": dense, "sparse": sparse})
    write_manifest(manifest, config.manifest_path)

    index, ids = load_dense_index(config=config)
    bm25, sparse_ids = load_bm25_index(config=config)
    assert index.ntotal == len(chunks) == len(ids) == len(sparse_ids)
    assert bm25 is not None
    assert search_dense("policy", 2, config=config, embedder=fake_embed)[0][0] in ids
    assert search_sparse("安全", 3, config=config)
    assert index_status(config)["ready"] is True

    with config.chunks_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({**chunks[0], "chunk_id": "changed"}) + "\n")
    assert index_status(config)["stale"] is True


def test_mixed_language_tokenization():
    tokens = tokenize("BGE-M3 支持中文 retrieval 2026")
    assert "bge-m3" in tokens
    assert "retrieval" in tokens
    assert any("中文" in token or token in {"中", "文"} for token in tokens)


def test_embedding_changes_rebuild_and_reject_old_index(tmp_path, monkeypatch):
    from dataclasses import replace

    import pytest

    from corpus import indexing
    from retrieval.manifest import IndexVersionError
    from retrieval.model_versions import MODEL_REVISIONS

    monkeypatch.setitem(MODEL_REVISIONS, 'fixture-embedder', 'revision-1')
    monkeypatch.setattr(indexing, 'build_dense_index',
                        lambda chunks, config: build_dense_index(chunks, config=config, embedder=fake_embed))
    config = RetrievalConfig(corpus_dir=tmp_path, dense_model='fixture-embedder')
    assert indexing.build_indexes(config, source=FIXTURE)['rebuilt']
    assert not indexing.build_indexes(config, source=FIXTURE)['rebuilt']

    for changed in (replace(config, dense_model='other-embedder'),
                    replace(config, random_seed=99)):
        assert not index_status(changed)['ready']
        with pytest.raises(IndexVersionError, match='rebuild'):
            load_dense_index(config=changed)
        assert indexing.build_indexes(changed, source=FIXTURE)['rebuilt']
        assert load_dense_index(config=changed)[0].ntotal > 0
        indexing.build_indexes(config, source=FIXTURE)

    monkeypatch.setitem(MODEL_REVISIONS, 'fixture-embedder', 'revision-2')
    assert not index_status(config)['ready']
    with pytest.raises(IndexVersionError, match='revision'):
        load_dense_index(config=config)
    assert indexing.build_indexes(config, source=FIXTURE)['rebuilt']
    assert not indexing.build_indexes(config, source=FIXTURE)['rebuilt']


def test_reranker_change_does_not_invalidate_dense_vectors(tmp_path):
    from dataclasses import replace

    from retrieval.manifest import validate_dense_config

    config = RetrievalConfig(corpus_dir=tmp_path)
    manifest = build_manifest([], config)
    validate_dense_config(manifest, replace(config, reranker_model='another-reranker'))


def test_incremental_dense_index_reuses_unchanged_and_encodes_only_new(tmp_path, monkeypatch):
    from corpus import indexing
    from retrieval.model_versions import MODEL_REVISIONS

    monkeypatch.setitem(MODEL_REVISIONS, "fixture-embedder", "rev-inc-1")
    encoded_batches = []

    def counting_embed(texts, **kwargs):
        encoded_batches.append(list(texts))
        return fake_embed(texts, **kwargs)

    monkeypatch.setattr(
        indexing,
        "build_dense_index",
        lambda chunks, config, cached_vectors=None: build_dense_index(
            chunks, config=config, embedder=counting_embed, cached_vectors=cached_vectors
        ),
    )

    src1 = tmp_path / "src1"
    src1.mkdir()
    (src1 / "p1.md").write_text("# Paper One\n" + "policy optimization evidence. " * 10, encoding="utf-8")
    (src1 / "p2.md").write_text("# Paper Two\n" + "value function estimation. " * 10, encoding="utf-8")

    idx1 = tmp_path / "idx1"
    cfg1 = RetrievalConfig(corpus_dir=idx1, chunk_size=140, overlap=20, min_chunk_chars=10,
                           dense_model="fixture-embedder")
    res1 = indexing.build_indexes(cfg1, source=src1)
    assert res1["rebuilt"] is True
    assert res1["dense"]["reused"] == 0
    initial_count = res1["dense"]["encoded"]
    assert initial_count == res1["chunk_count"]

    # Add a third paper and build into a new staging directory reusing idx1 (Web atomic publish path).
    src2 = tmp_path / "src2"
    src2.mkdir()
    for name in ("p1.md", "p2.md"):
        (src2 / name).write_text((src1 / name).read_text(encoding="utf-8"), encoding="utf-8")
    (src2 / "p3.md").write_text("# Paper Three\n" + "安全对齐与可信检索机制。" * 10, encoding="utf-8")

    idx2 = tmp_path / "idx2"
    cfg2 = RetrievalConfig(corpus_dir=idx2, chunk_size=140, overlap=20, min_chunk_chars=10,
                           dense_model="fixture-embedder")
    encoded_batches.clear()
    res2 = indexing.build_indexes(cfg2, source=src2, reuse_from=cfg1)
    assert res2["rebuilt"] is True
    assert res2["dense"]["reused"] == initial_count
    assert res2["dense"]["encoded"] == res2["chunk_count"] - initial_count
    assert len(encoded_batches) == 1 and len(encoded_batches[0]) == res2["dense"]["encoded"]

    # Vectors must be bit-exact identical to a fresh full build.
    idx_fresh = tmp_path / "idx_fresh"
    cfg_fresh = RetrievalConfig(corpus_dir=idx_fresh, chunk_size=140, overlap=20, min_chunk_chars=10,
                                dense_model="fixture-embedder")
    indexing.build_indexes(cfg_fresh, source=src2, force=True)
    inc_index, inc_ids = load_dense_index(config=cfg2)
    fresh_index, fresh_ids = load_dense_index(config=cfg_fresh)
    assert inc_ids == fresh_ids
    assert np.array_equal(inc_index.reconstruct_n(0, inc_index.ntotal),
                          fresh_index.reconstruct_n(0, fresh_index.ntotal))

    # Removing a paper in-place reuses 100% of remaining vectors with 0 embedder calls.
    encoded_batches.clear()
    res3 = indexing.build_indexes(cfg2, source=src1)
    assert res3["rebuilt"] is True
    assert res3["dense"]["reused"] == initial_count
    assert res3["dense"]["encoded"] == 0
    assert encoded_batches == []


def test_incremental_reuse_invalidates_on_model_seed_revision_or_toggle(tmp_path, monkeypatch):
    from dataclasses import replace

    from corpus import indexing
    from retrieval.model_versions import MODEL_REVISIONS

    monkeypatch.setitem(MODEL_REVISIONS, "fixture-embedder", "rev-a")
    monkeypatch.setitem(MODEL_REVISIONS, "other-embedder", "rev-b")
    monkeypatch.setattr(
        indexing,
        "build_dense_index",
        lambda chunks, config, cached_vectors=None: build_dense_index(
            chunks, config=config, embedder=fake_embed, cached_vectors=cached_vectors
        ),
    )

    cfg1 = RetrievalConfig(corpus_dir=tmp_path / "base", chunk_size=140, overlap=20,
                           min_chunk_chars=10, dense_model="fixture-embedder")
    base = indexing.build_indexes(cfg1, source=FIXTURE)
    assert base["dense"]["encoded"] > 0

    # Toggle off disables reuse.
    monkeypatch.setenv("PAPERAGENT_INCREMENTAL_INDEX", "0")
    off = indexing.build_indexes(replace(cfg1, corpus_dir=tmp_path / "off"), source=FIXTURE, reuse_from=cfg1)
    assert off["dense"]["reused"] == 0 and off["dense"]["encoded"] == base["chunk_count"]
    monkeypatch.delenv("PAPERAGENT_INCREMENTAL_INDEX", raising=False)

    # Seed change invalidates reuse.
    seed_changed = indexing.build_indexes(
        replace(cfg1, corpus_dir=tmp_path / "seed", random_seed=99), source=FIXTURE, reuse_from=cfg1
    )
    assert seed_changed["dense"]["reused"] == 0

    # Model change invalidates reuse.
    model_changed = indexing.build_indexes(
        replace(cfg1, corpus_dir=tmp_path / "model", dense_model="other-embedder"), source=FIXTURE, reuse_from=cfg1
    )
    assert model_changed["dense"]["reused"] == 0

    # Model revision change invalidates reuse.
    monkeypatch.setitem(MODEL_REVISIONS, "fixture-embedder", "rev-a2")
    rev_changed = indexing.build_indexes(
        replace(cfg1, corpus_dir=tmp_path / "rev"), source=FIXTURE, reuse_from=cfg1
    )
    assert rev_changed["dense"]["reused"] == 0


def test_web_library_incremental_rebuild_reuses_active_index_vectors(tmp_path, monkeypatch):
    from corpus import indexing
    from retrieval.model_versions import MODEL_REVISIONS
    from web.library import Library
    from web.store import Store

    monkeypatch.setitem(MODEL_REVISIONS, "fixture-embedder", "rev-web-1")
    monkeypatch.setattr(
        indexing,
        "build_dense_index",
        lambda chunks, config, cached_vectors=None: build_dense_index(
            chunks, config=config, embedder=fake_embed, cached_vectors=cached_vectors
        ),
    )

    root = tmp_path / "workbench"
    root.mkdir()
    cfg = RetrievalConfig(corpus_dir=tmp_path / "base_corpus", chunk_size=140, overlap=20,
                          min_chunk_chars=10, dense_model="fixture-embedder")
    lib = Library(Store(root), root, cfg)

    f1 = tmp_path / "a.md"
    f1.write_text("# Alpha\n" + "policy gradient optimization method. " * 8, encoding="utf-8")
    lib.import_file(f1, "a.md", metadata={"paper_id": "alpha", "title": "Alpha"})
    first = lib.rebuild()
    assert first["paper_count"] == 1
    assert first["reused_vectors"] == 0 and first["encoded_vectors"] > 0

    f2 = tmp_path / "b.md"
    f2.write_text("# Beta\n" + "value estimation and 安全对齐分析。" * 8, encoding="utf-8")
    lib.import_file(f2, "b.md", metadata={"paper_id": "beta", "title": "Beta"})
    second = lib.rebuild()
    assert second["paper_count"] == 2
    assert second["reused_vectors"] == first["encoded_vectors"]
    assert second["encoded_vectors"] > 0
    assert "复用" in second["message"]
    assert len(list((root / "indexes").iterdir())) == 1
    assert index_status(lib.config)["ready"] is True
