"""Refresh existing PDF papers in the PaperAgent workbench with Markdown table extraction
and perform an incremental FAISS dense index rebuild (reusing unchanged chunk vectors).

Zero cloud API calls. Preserves all original PDFs and historical benchmark corpora.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from corpus.pdf_text import extract_text_from_pdf
from retrieval.chunking import load_chunks
from retrieval.config import RetrievalConfig
from web.library import Library
from web.store import Store

OUT_PATH = Path("benchmarks/scale-80/table_refresh_metrics.json")


def main() -> None:
    os.environ["PAPERAGENT_INCREMENTAL_INDEX"] = "1"
    os.environ["PAPERAGENT_PDF_TABLES"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"

    home = Path.home()
    data_dir = home / "antigravity-runtime" / ".paperagent"
    base = home / "PaperAgent"
    store = Store(data_dir)
    cfg = RetrievalConfig(corpus_dir=base / "corpus", cache_dir=base / ".cache/models")
    library = Library(store, data_dir, cfg)

    with store.connect() as db:
        rows = db.execute("SELECT id, original, text FROM papers ORDER BY rowid").fetchall()

    t_extract = time.perf_counter()
    pdf_total = 0
    updated_papers = 0
    papers_with_tables = 0
    total_table_blocks = 0
    errors: list[dict] = []

    for row in rows:
        pid = row["id"]
        orig = row["original"]
        if not orig or not str(orig).lower().endswith(".pdf") or not Path(orig).is_file():
            continue
        pdf_total += 1
        try:
            new_text = extract_text_from_pdf(Path(orig), tables=True)
        except Exception as exc:
            errors.append({"paper_id": pid, "error": f"{type(exc).__name__}: {exc}"})
            continue
        if not new_text.strip():
            continue
        table_count = new_text.count("\n| ---")
        if table_count > 0:
            papers_with_tables += 1
            total_table_blocks += table_count
        if new_text != row["text"]:
            with store.connect() as db:
                db.execute("UPDATE papers SET text=?, indexed=0 WHERE id=?", (new_text, pid))
            updated_papers += 1

    extract_sec = round(time.perf_counter() - t_extract, 2)
    print(
        f"EXTRACT DONE ({extract_sec}s): pdf_total={pdf_total}, updated={updated_papers}, "
        f"papers_with_tables={papers_with_tables}, total_table_blocks={total_table_blocks}, errors={len(errors)}",
        flush=True,
    )

    t_rebuild = time.perf_counter()
    rebuild_res = library.rebuild()
    rebuild_sec = round(time.perf_counter() - t_rebuild, 2)

    chunks = load_chunks(library.config.chunks_path)
    table_chunks = sum(1 for c in chunks if c["text"].startswith("|") and "\n| ---" in c["text"])
    reused = rebuild_res.get("reused_vectors", 0)
    encoded = rebuild_res.get("encoded_vectors", 0)
    reuse_rate = round(reused / max(1, reused + encoded) * 100, 1)

    payload = {
        "paper_count": len(rows),
        "pdf_total": pdf_total,
        "updated_papers": updated_papers,
        "papers_with_tables": papers_with_tables,
        "total_table_blocks_extracted": total_table_blocks,
        "extract_seconds": extract_sec,
        "rebuild_seconds": rebuild_sec,
        "total_chunks_after": len(chunks),
        "table_chunks_after": table_chunks,
        "reused_vectors": reused,
        "encoded_vectors": encoded,
        "vector_reuse_pct": reuse_rate,
        "rebuild_message": rebuild_res.get("message", ""),
        "errors": errors,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("REBUILD DONE:", json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
