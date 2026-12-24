"""Verify PDF table-to-Markdown extraction, table-aware chunking, and PDF reader highlight compatibility."""
from __future__ import annotations

import pymupdf

from corpus.pdf_text import extract_text_from_pdf, table_rows_to_markdown
from retrieval.chunking import build_chunks_for_paper, split_into_chunks, split_into_lines_with_sections
from retrieval.config import RetrievalConfig
from web.library import Library
from web.store import Store


def test_table_rows_to_markdown_booktabs_unzip_and_filters():
    # Real LaTeX booktabs shape: multiple body rows grouped into newline-separated cells.
    raw = [
        ["Model", "Without FlashAttention", "FlashAttention", "FlashAttention-2"],
        [
            "GPT3-1.3B 2k\nGPT3-1.3B 8k\nGPT3-2.7B 2k",
            "142 TFLOPs/s\n72 TFLOPs/s\n149 TFLOPs/s",
            "189 TFLOPs/s\n170 TFLOPs/s\n189 TFLOPs/s",
            "196 TFLOPs/s\n220 TFLOPs/s\n205 TFLOPs/s",
        ],
    ]
    md = table_rows_to_markdown(raw)
    assert md is not None
    lines = md.splitlines()
    assert len(lines) == 5
    assert lines[0] == "| Model | Without FlashAttention | FlashAttention | FlashAttention-2 |"
    assert lines[1] == "| --- | --- | --- | --- |"
    assert lines[2] == "| GPT3-1.3B 2k | 142 TFLOPs/s | 189 TFLOPs/s | 196 TFLOPs/s |"
    assert lines[3] == "| GPT3-1.3B 8k | 72 TFLOPs/s | 170 TFLOPs/s | 220 TFLOPs/s |"
    assert lines[4] == "| GPT3-2.7B 2k | 149 TFLOPs/s | 189 TFLOPs/s | 205 TFLOPs/s |"

    # Pipe characters inside cell content must be escaped.
    escaped = table_rows_to_markdown([["Metric", "Formula"], ["Loss", "a|b"]])
    assert escaped is not None and r"a\|b" in escaped

    # Non-table boxes must be rejected: 1-column, sparse empty grid, and long 2-column prose.
    assert table_rows_to_markdown([["Only one column"], ["Second row"]]) is None
    assert table_rows_to_markdown([["A", "", "", ""], ["", "", "", ""], ["", "", "", ""]]) is None
    long_prose = " ".join(["sentence"] * 40)
    assert table_rows_to_markdown([[long_prose, long_prose], [long_prose, long_prose]]) is None


def test_large_markdown_table_splits_on_row_boundaries_repeating_header():
    header = "| Method | Accuracy | Latency |\n| --- | --- | --- |"
    body = [f"| ModelVariant-{i:02d} | {80 + i % 15}.{i % 10}% | {12 + i} ms |" for i in range(20)]
    doc = "Experiments\nWe evaluate twenty model variants below.\n\n" + header + "\n" + "\n".join(body) + "\n\nResults show steady gains."
    chunks = split_into_chunks(split_into_lines_with_sections(doc), chunk_size=320, overlap=60, strategy="sliding")
    table_chunks = [text for text, sec in chunks if text.startswith("| Method |")]
    assert len(table_chunks) >= 3
    for tc in table_chunks:
        lines = tc.splitlines()
        assert lines[0] == "| Method | Accuracy | Latency |"
        assert lines[1] == "| --- | --- | --- |"
        assert len(lines) >= 3
    # Every body row must appear in full in at least one table chunk.
    joined = "\n".join(table_chunks)
    for row in body:
        assert row in joined


def test_synthetic_pdf_table_extraction_chunking_and_reader_highlight(tmp_path):
    pdf_path = tmp_path / "table_paper.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=612, height=792)
        page.insert_text((50, 60), "Experiments", fontsize=14)
        page.insert_text((50, 90), "Table 1 summarizes accuracy across three benchmarks.", fontsize=11)

        # Draw a crisp 4x3 ruled grid table so PyMuPDF find_tables detects it cleanly.
        xs = [50, 210, 340, 470]
        ys = [120, 150, 180, 210]
        shape = page.new_shape()
        for y in ys:
            shape.draw_line((xs[0], y), (xs[-1], y))
        for x in xs:
            shape.draw_line((x, ys[0]), (x, ys[-1]))
        shape.finish(color=(0, 0, 0), width=1)
        shape.commit()

        grid = [
            ["MethodName", "PopQA", "PubHealth"],
            ["BaselineRAG", "41.8%", "67.8%"],
            ["SelfRAGModel", "54.9%", "72.4%"],
        ]
        for r_idx, row in enumerate(grid):
            for c_idx, cell in enumerate(row):
                page.insert_text((xs[c_idx] + 8, ys[r_idx] + 20), cell, fontsize=10)
        page.insert_text((50, 255), "These results confirm that SelfRAGModel improves both benchmarks.", fontsize=11)
        doc.save(pdf_path)

    extracted = extract_text_from_pdf(pdf_path)
    assert "| MethodName | PopQA | PubHealth |" in extracted
    assert "| --- | --- | --- |" in extracted
    assert "| SelfRAGModel | 54.9% | 72.4% |" in extracted

    # Disabling tables falls back to plain extraction without Markdown pipes.
    plain = extract_text_from_pdf(pdf_path, tables=False)
    assert "| --- |" not in plain and "SelfRAGModel" in plain

    chunks = build_chunks_for_paper({"paper_id": "tpaper", "title": "Table Paper"}, extracted, strategy="sliding")
    table_chunks = [c for c in chunks if c["text"].startswith("| MethodName |")]
    assert len(table_chunks) == 1
    assert "\n| SelfRAGModel | 54.9% | 72.4% |" in table_chunks[0]["text"]

    # Import into Library and verify PDF reader page lookup + character highlight offsets work for Markdown table chunks.
    lib = Library(Store(tmp_path / "ws"), tmp_path / "ws", RetrievalConfig(corpus_dir=tmp_path / "corpus"))
    copy_pdf = tmp_path / "upload.pdf"
    copy_pdf.write_bytes(pdf_path.read_bytes())
    lib.import_file(copy_pdf, "Table Paper.pdf", metadata={"paper_id": "tpaper", "title": "Table Paper"})

    pages = lib.reference_pages("tpaper", table_chunks)
    assert pages == [1]
    locations = lib.reference_locations("tpaper", table_chunks)
    assert locations and all(loc["page"] == 1 for loc in locations)
