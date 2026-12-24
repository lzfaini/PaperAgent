"""Extract normalized text from single- and double-column research PDFs, with Markdown table recovery."""

import os
import re
import unicodedata
from pathlib import Path


def _classify_block(block: tuple, mid_x: float, tolerance: float = 5.0) -> str:
    """Classify a text block as left-column, right-column, or full-width."""
    x0, x1 = block[0], block[2]
    if x1 <= mid_x + tolerance:
        return "left"
    if x0 >= mid_x - tolerance:
        return "right"
    return "full"


def ordered_text_blocks(page):
    """Read each column top-to-bottom, separated by full-width headings."""
    mid_x = page.rect.width / 2
    text_blocks = sorted(
        (b for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()),
        key=lambda b: b[1],
    )
    bands: list[list[tuple[str, tuple]]] = []
    current: list[tuple[str, tuple]] = []
    for block in text_blocks:
        column = _classify_block(block, mid_x)
        if column == "full":
            if current:
                bands.append(current)
                current = []
            bands.append([("full", block)])
        else:
            current.append((column, block))
    if current:
        bands.append(current)

    # Reading left then right avoids interleaving sentences from parallel columns.
    blocks = []
    for band in bands:
        for wanted in ("full", "left", "right"):
            blocks.extend(block for column, block in band if column == wanted)
    return blocks


def _order_page_text(page) -> str:
    return "\n".join(block[4] for block in ordered_text_blocks(page))


def _clean_cell(value: str) -> str:
    text = re.sub(r"\s+", " ", value or "").strip()
    return text.replace("|", r"\|")


def _expand_booktabs_row(row: list) -> list[list[str]]:
    """Unzip LaTeX booktabs body rows where PyMuPDF groups multiple unruled lines per cell."""
    split_cells = [[part.strip() for part in str(cell or "").splitlines() if part.strip()] for cell in row]
    multi_counts = {len(parts) for parts in split_cells if len(parts) > 1}
    if len(multi_counts) == 1:
        count = next(iter(multi_counts))
        expanded = []
        for idx in range(count):
            sub_row = []
            for parts in split_cells:
                if len(parts) == count:
                    sub_row.append(_clean_cell(parts[idx]))
                elif len(parts) == 1 and idx == 0:
                    sub_row.append(_clean_cell(parts[0]))
                else:
                    sub_row.append("")
            expanded.append(sub_row)
        return expanded
    return [[_clean_cell(" ".join(parts)) for parts in split_cells]]


def table_rows_to_markdown(raw_rows: list[list]) -> str | None:
    """Convert extracted table matrix to a clean Markdown table, filtering non-table layout boxes."""
    if not raw_rows or not isinstance(raw_rows, list):
        return None
    ncols = max((len(r) for r in raw_rows if isinstance(r, list)), default=0)
    if ncols < 2:
        return None
    rows: list[list[str]] = []
    for raw in raw_rows:
        if not isinstance(raw, list):
            continue
        padded = list(raw) + [""] * (ncols - len(raw))
        for sub in _expand_booktabs_row(padded):
            if any(cell for cell in sub):
                rows.append(sub)
    if len(rows) < 2:
        return None
    # Drop completely empty columns.
    active_cols = [c for c in range(ncols) if any(row[c] for row in rows)]
    if len(active_cols) < 2:
        return None
    rows = [[row[c] for c in active_cols] for row in rows]
    ncols = len(active_cols)

    non_empty = [cell for row in rows for cell in row if cell]
    total_cells = len(rows) * ncols
    if len(non_empty) / max(1, total_cells) < 0.35:
        return None
    avg_len = sum(len(cell) for cell in non_empty) / max(1, len(non_empty))
    if avg_len > 140:
        return None

    header = rows[0]
    divider = ["---"] * ncols
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(divider) + " |",
    ]
    for body_row in rows[1:]:
        lines.append("| " + " | ".join(body_row) + " |")
    return "\n".join(lines)


def _overlap_ratio(block_bbox: tuple, table_bbox: tuple) -> float:
    bx0, by0, bx1, by1 = block_bbox[:4]
    tx0, ty0, tx1, ty1 = table_bbox[:4]
    ix0, iy0 = max(bx0, tx0), max(by0, ty0)
    ix1, iy1 = min(bx1, tx1), min(by1, ty1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    block_area = max(1e-6, (bx1 - bx0) * (by1 - by0))
    return ((ix1 - ix0) * (iy1 - iy0)) / block_area


def _extract_page_tables(page) -> list[tuple[tuple, str]]:
    if not hasattr(page, "find_tables"):
        return []
    try:
        finder = page.find_tables()
    except Exception:
        return []
    results: list[tuple[tuple, str]] = []
    for table in getattr(finder, "tables", ()) or ():
        try:
            md = table_rows_to_markdown(table.extract())
        except Exception:
            continue
        if md:
            results.append((tuple(table.bbox), md))
    results.sort(key=lambda item: (item[0][1], item[0][0]))
    return results


def _order_page_text_with_tables(page) -> str:
    tables = _extract_page_tables(page)
    if not tables:
        return _order_page_text(page)
    blocks = ordered_text_blocks(page)
    emitted: set[int] = set()
    parts: list[str] = []
    for block in blocks:
        matched_idx = None
        cx = (block[0] + block[2]) / 2
        cy = (block[1] + block[3]) / 2
        for idx, (tbbox, _) in enumerate(tables):
            inside = tbbox[0] <= cx <= tbbox[2] and tbbox[1] <= cy <= tbbox[3]
            if inside or _overlap_ratio(block, tbbox) >= 0.5:
                matched_idx = idx
                break
        if matched_idx is not None:
            if matched_idx not in emitted:
                parts.append("\n" + tables[matched_idx][1] + "\n")
                emitted.add(matched_idx)
        else:
            parts.append(block[4])
    for idx, (_, md) in enumerate(tables):
        if idx not in emitted:
            parts.append("\n" + md + "\n")
    return "\n".join(parts)


def extract_text_from_pdf(pdf_path: Path, *, tables: bool | None = None) -> str:
    """Extract page text (with Markdown table recovery by default) and normalize ligatures."""
    import pymupdf

    use_tables = (os.getenv("PAPERAGENT_PDF_TABLES", "1") != "0") if tables is None else bool(tables)
    with pymupdf.open(pdf_path) as document:
        extractor = _order_page_text_with_tables if use_tables else _order_page_text
        text = "\n".join(extractor(page) for page in document)
    return unicodedata.normalize("NFKC", text)
