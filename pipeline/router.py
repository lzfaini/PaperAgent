"""Complexity-aware automatic routing between Single-Agent QA and Multi-Agent Research."""
from __future__ import annotations

import os
import re
from collections.abc import Mapping

from retrieval.scoped_budget import normalize

COMPARISON_CUE = re.compile(
    r"比较|对比|区别|差异|异同|不同|优劣|优缺点|各自|分别|相比|对照|"
    r"\b(?:vs\.?|versus|compare|comparison|compared|difference|differences|contrast|distinguish)\b",
    re.I,
)
FOLLOW_UP_PROVENANCE = re.compile(
    r"上一轮|上一个回答|刚才|前面(?:的)?(?:回答|提到)|报告[里中]|上述|哪(?:几)?(?:个)?段落|哪段原文|原文出处|引用(?:了)?哪|来源段落|"
    r"\b(?:previous answer|prior answer|which passages?|provenance|earlier report)\b",
    re.I,
)
GENERIC_PREFIXES = {
    "a", "an", "the", "on", "in", "of", "for", "towards", "learning", "training",
    "improving", "evaluating", "benchmarking", "language", "models", "agents", "survey",
}


GREEK_ALIASES = {"τ": "tau", "Τ": "tau", "α": "alpha", "Α": "alpha", "β": "beta", "Β": "beta"}
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[-_.'][A-Za-z0-9]+)*")
JOINABLE_GAP = re.compile(r"^[\s\-_.'/:]*$")


def _preprocess_symbols(text: str) -> str:
    for sym, word in GREEK_ALIASES.items():
        if sym in text:
            text = text.replace(sym, word)
    return text


def _token_spans(text: str, max_words: int = 8) -> dict[str, list[tuple[int, int]]]:
    """Build normalized contiguous 1..max_words token spans with exact character offsets."""
    matches = list(TOKEN_PATTERN.finditer(text))
    spans: dict[str, list[tuple[int, int]]] = {}
    for i, first in enumerate(matches):
        acc = normalize(first.group(0))
        if acc:
            spans.setdefault(acc, []).append((first.start(), first.end()))
        prev_end = first.end()
        for j in range(i + 1, min(len(matches), i + max_words)):
            nxt = matches[j]
            if not JOINABLE_GAP.match(text[prev_end:nxt.start()]):
                break
            acc += normalize(nxt.group(0))
            prev_end = nxt.end()
            if acc:
                spans.setdefault(acc, []).append((first.start(), nxt.end()))
    return spans


def _phrase_spans(text: str, needle: str) -> list[tuple[int, int]]:
    """Find exact normalized occurrences of long full titles with character offsets."""
    chars: list[str] = []
    offsets: list[int] = []
    for idx, ch in enumerate(text):
        norm = normalize(ch)
        if norm:
            for c in norm:
                chars.append(c)
                offsets.append(idx)
    haystack = "".join(chars)
    found: list[tuple[int, int]] = []
    pos = 0
    while True:
        hit = haystack.find(needle, pos)
        if hit < 0:
            break
        start = offsets[hit]
        end = offsets[hit + len(needle) - 1] + 1
        # Enforce Latin/digit word boundaries so substrings never bleed into longer tokens.
        left_ok = start == 0 or not text[start - 1].isalnum() or ord(text[start - 1]) > 127
        right_ok = end >= len(text) or not text[end].isalnum() or ord(text[end]) > 127
        if left_ok and right_ok:
            found.append((start, end))
        pos = hit + 1
    return found


def _title_prefix(title: str) -> str:
    return title.split(":", 1)[0].strip() if ":" in title else title.strip()


def match_papers(query: str, catalog: Mapping[str, str]) -> list[str]:
    """Identify local paper_ids via span-based matching with longest-match subsumption.

    Prevents sister-paper collisions (e.g. 'SAM 2' subsumes 'SAM', 'FlashAttention 2'
    subsumes 'FlashAttention', 'LLaVA 1.5' subsumes 'LLaVA', 'Visual WebArena' subsumes
    'WebArena') while preserving genuine co-mentions like 'SAM 和 SAM 2'.
    """
    if not query or not catalog:
        return []
    text = _preprocess_symbols(query)
    spans_by_key = _token_spans(text)

    hits: list[tuple[int, int, str]] = []
    for pid, title in catalog.items():
        title_str = title or ""
        key = normalize(pid)
        full = normalize(_preprocess_symbols(title_str))
        prefix_raw = _title_prefix(title_str)
        prefix = normalize(_preprocess_symbols(prefix_raw))

        paper_spans: set[tuple[int, int]] = set()
        if len(key) >= 3 and key in spans_by_key:
            paper_spans.update(spans_by_key[key])
        if (
            ":" in title_str
            and len(prefix) >= 4
            and prefix_raw.casefold() not in GENERIC_PREFIXES
            and prefix in spans_by_key
        ):
            paper_spans.update(spans_by_key[prefix])
        if len(full) >= 12:
            if full in spans_by_key:
                paper_spans.update(spans_by_key[full])
            else:
                paper_spans.update(_phrase_spans(text, full))

        for start, end in paper_spans:
            hits.append((start, end, pid))

    if not hits:
        return []

    # Longest-match span subsumption: drop any hit strictly covered by a longer match for another paper.
    kept: list[tuple[int, int, str]] = []
    for s1, e1, p1 in hits:
        subsumed = any(
            p2 != p1 and s2 <= s1 and e1 <= e2 and (e2 - s2) > (e1 - s1)
            for s2, e2, p2 in hits
        )
        if not subsumed:
            kept.append((s1, e1, p1))

    kept.sort(key=lambda item: (item[0], -(item[1] - item[0]), item[2]))
    return list(dict.fromkeys(pid for _, _, pid in kept))


def catalog_from_searcher(searcher) -> dict[str, str]:
    try:
        chunks = getattr(searcher, "chunks", None)
    except (OSError, ValueError):
        return {}
    if not isinstance(chunks, Mapping):
        return {}
    catalog: dict[str, str] = {}
    for doc in chunks.values():
        if isinstance(doc, Mapping) and doc.get("paper_id"):
            catalog.setdefault(str(doc["paper_id"]), str(doc.get("title", ""))[:160])
    return catalog


def route_query(
    question: str,
    catalog: Mapping[str, str],
    *,
    online_enabled: bool = False,
    has_history: bool = False,
    profile_change: bool = False,
) -> dict:
    """Choose between single_agent and multi_agent based on explicit command or task complexity."""
    text = (question or "").strip()
    parts = text.split(maxsplit=1)
    if parts[:1] == ["/research"]:
        topic = parts[1].strip() if len(parts) > 1 else ""
        return {
            "route": "multi_agent",
            "reason": "explicit_command",
            "topic": topic,
            "named": match_papers(topic, catalog),
        }

    named = match_papers(text, catalog)
    if os.getenv("PAPERAGENT_AUTO_ROUTE", "1") == "0":
        return {"route": "single_agent", "reason": "auto_route_disabled", "topic": text, "named": named}
    if online_enabled:
        return {"route": "single_agent", "reason": "online_enabled", "topic": text, "named": named}
    if profile_change:
        return {"route": "single_agent", "reason": "profile_update", "topic": text, "named": named}
    if has_history and FOLLOW_UP_PROVENANCE.search(text):
        return {"route": "single_agent", "reason": "follow_up_provenance", "topic": text, "named": named}

    if 2 <= len(named) <= 4 and COMPARISON_CUE.search(text):
        return {
            "route": "multi_agent",
            "reason": "auto_multi_paper_comparison",
            "topic": text,
            "named": named,
        }
    return {"route": "single_agent", "reason": "single_or_general", "topic": text, "named": named}
