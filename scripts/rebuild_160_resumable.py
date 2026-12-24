"""Resumable incremental FAISS + BM25 rebuild for the 160-paper PaperAgent workbench.

Reuses 100% of existing active-index vectors via SHA-256 text digest, encodes only
newly added chunks in 250-chunk persistent `.npz` checkpoints (safe across restarts),
then atomically publishes the 160-paper index via `Library.rebuild()`.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval.chunking import build_chunks_from_source, load_chunks
from retrieval.config import RetrievalConfig
from retrieval.dense_index import _text_digest, embed_texts, load_reusable_vectors
from web.library import Library
from web.store import Store, dumps


def save_checkpoint(path: Path, model_name: str, store_map: dict[str, np.ndarray]) -> None:
    if not store_map:
        return
    keys = list(store_map.keys())
    matrix = np.stack([store_map[k] for k in keys], axis=0).astype("float32")
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        model_name=np.array(model_name),
        digests=np.array(keys),
        vectors=matrix,
    )
    tmp.replace(path)


def main() -> int:
    os.environ["PAPERAGENT_INCREMENTAL_INDEX"] = "1"
    os.environ["PAPERAGENT_PDF_TABLES"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"

    home = Path.home()
    data_dir = home / "antigravity-runtime" / ".paperagent"
    base = home / "PaperAgent"
    ckpt_path = data_dir / "vector_checkpoint_160.npz"

    store = Store(data_dir)
    cfg = RetrievalConfig(corpus_dir=base / "corpus", cache_dir=base / ".cache/models")
    library = Library(store, data_dir, cfg)

    with store.connect() as db:
        rows = db.execute("SELECT * FROM papers").fetchall()
    total_papers = len(rows)
    print(f"Workbench DB papers: {total_papers}", flush=True)

    # 1. Load existing active-index vectors (reusing all 80-paper vectors)
    base_reused = load_reusable_vectors(library.config, cfg)
    base_reused_count = len(base_reused)

    # 2. Load any resumable checkpoint vectors already encoded in prior run
    ckpt_map: dict[str, np.ndarray] = {}
    if ckpt_path.is_file():
        with np.load(ckpt_path, allow_pickle=False) as pack:
            if str(pack["model_name"].item()) == cfg.dense_model:
                digests = pack["digests"]
                vecs = np.asarray(pack["vectors"], dtype="float32")
                for i, dg in enumerate(digests):
                    ckpt_map[str(dg)] = vecs[i]
        print(f"Resumed {len(ckpt_map)} vectors from {ckpt_path.name}", flush=True)

    # 3. Compute exact 160-paper chunks via the same pipeline as Library.rebuild()
    with tempfile.TemporaryDirectory(prefix="paperagent-chunks160-") as tmp_str:
        tmp_dir = Path(tmp_str)
        src = tmp_dir / "documents.jsonl"
        records = [{**json.loads(r["metadata"]), "paper_id": r["id"], "text": r["text"]} for r in rows]
        src.write_text("\n".join(dumps(r) for r in records), encoding="utf-8")
        tmp_cfg = replace(cfg, corpus_dir=tmp_dir)
        chunks, _ = build_chunks_from_source(src, tmp_cfg)

    all_digests: dict[str, str] = {}
    for c in chunks:
        dg = _text_digest(c["text"])
        if dg not in all_digests:
            all_digests[dg] = c["text"]

    missing_items = [(dg, txt) for dg, txt in all_digests.items() if dg not in base_reused and dg not in ckpt_map]
    # Sort by length to minimize Transformer padding waste on CPU
    missing_items.sort(key=lambda pair: len(pair[1]))
    already_reused_chunks = sum(1 for c in chunks if _text_digest(c["text"]) in base_reused)
    print(
        f"Total chunks={len(chunks)}, unique_digests={len(all_digests)}, "
        f"active_index_reused={already_reused_chunks}, ckpt_resumed={len(ckpt_map)}, "
        f"remaining_to_encode={len(missing_items)}",
        flush=True,
    )

    # 4. Encode remaining missing digests in 256-chunk resumable waves
    t_enc = time.perf_counter()
    wave_size = 256
    encoded_now = 0
    for start in range(0, len(missing_items), wave_size):
        batch = missing_items[start:start + wave_size]
        t_w = time.perf_counter()
        vecs = embed_texts(
            [txt for _, txt in batch],
            batch_size=32,
            model_name=cfg.dense_model,
            device=cfg.device,
            cache_dir=cfg.cache_dir,
            random_seed=cfg.random_seed,
            show_progress=False,
        )
        for (dg, _), vec in zip(batch, vecs):
            ckpt_map[dg] = vec
        encoded_now += len(batch)
        save_checkpoint(ckpt_path, cfg.dense_model, ckpt_map)
        elapsed = time.perf_counter() - t_enc
        rate = encoded_now / max(elapsed, 0.1)
        eta_min = (len(missing_items) - encoded_now) / max(rate, 0.01) / 60.0
        print(
            f"[encode {encoded_now}/{len(missing_items)}] wave={time.perf_counter() - t_w:.1f}s "
            f"rate={rate:.1f} chunks/s ETA={eta_min:.1f}m (checkpoint saved)",
            flush=True,
        )
    encode_sec = round(time.perf_counter() - t_enc, 2)

    # 5. Atomically publish 160-paper FAISS + BM25 index via Library.rebuild()
    os.environ["PAPERAGENT_VECTOR_CACHE"] = str(ckpt_path)
    t_pub = time.perf_counter()
    rebuild_res = library.rebuild()
    publish_sec = round(time.perf_counter() - t_pub, 2)
    os.environ.pop("PAPERAGENT_VECTOR_CACHE", None)

    # Clean temporary checkpoint after atomic publish succeeds
    ckpt_path.unlink(missing_ok=True)

    final_chunks = load_chunks(library.config.chunks_path)
    table_chunks = sum(1 for c in final_chunks if c["text"].startswith("|") and "\n| ---" in c["text"])
    with store.connect() as db:
        total_tables_blocks = sum(
            (r["text"] or "").count("\n| ---") for r in db.execute("SELECT text FROM papers").fetchall()
        )
        papers_with_tables = sum(
            1 for r in db.execute("SELECT text FROM papers").fetchall() if "\n| ---" in (r["text"] or "")
        )

    report = {
        "total_papers": total_papers,
        "total_chunks": len(final_chunks),
        "table_chunks": table_chunks,
        "papers_with_tables": papers_with_tables,
        "total_table_blocks": total_tables_blocks,
        "reused_from_80_paper_index": already_reused_chunks,
        "newly_encoded_unique_chunks": len(ckpt_map),
        "vector_reuse_from_80_pct": round(already_reused_chunks / max(1, len(final_chunks)) * 100, 1),
        "encode_seconds": encode_sec,
        "atomic_publish_seconds": publish_sec,
        "active_index": library.config.corpus_dir.name,
        "rebuild_message": rebuild_res.get("message", ""),
    }
    out = ROOT / "benchmarks" / "scale-160" / "ingestion_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("160-PAPER REBUILD COMPLETE:", json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
