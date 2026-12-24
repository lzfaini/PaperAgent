"""Conservative clause boundaries; keep the original sentence for resolving subjects."""
import os
import re
from pipeline.citations import CITATION_PATTERN as CITE


def enabled():
    return os.getenv("PAPERAGENT_ATOMIC", "1") == "1"


RULES = (
    "Units sharing sentence_id are clauses of one sentence. Use sentence only to resolve "
    "subjects and qualifiers. Judge only text. For shared citations select ONLY supporting "
    "sources from the candidates for each clause; collectively account for every source. "
    "A true neighboring clause cannot justify a false one. Never drop conditions or negation.\n"
)

BOUNDARY = re.compile(
    r"[；;]\s*|[，,]\s*(?:并且|而且|同时|并(?=将|使|能|可|提|降|在|支|采|通)|此外|但(?:是)?|"
    r"(?:and|but|while)\s+)|并且|而且|"
    r"\s+and\s+(?=(?:increases?|decreases?|improves?|reduces?|achieves?|uses?|supports?)\s)",
    re.I)


def split(sentences):
    result = []
    for sid, sentence in enumerate(sentences, 1):
        parts = [p.strip() for p in BOUNDARY.split(sentence)]
        refs = [CITE.findall(p) for p in parts]
        # Inherit only a final citation group, never borrow from an adjacent sentence.
        shared = len(parts) > 1 and bool(refs[-1]) and not any(refs[:-1])
        if (not (shared or all(refs)) or
                re.search(r"如果|若|除非|并非|不但|不仅|\b(if|unless|neither|not only)\b", sentence, re.I)
                or any(len(CITE.sub("", p).strip(" 。.！?")) < 3 for p in parts)):
            parts, refs, shared = [sentence], [CITE.findall(sentence)], False
        for i, part in enumerate(parts):
            unit = dict(id=len(result)+1, text=part, citations=refs[-1] if shared else refs[i])
            if len(parts) > 1:
                unit.update(sentence_id=sid, sentence=sentence, shared=shared)
            result.append(unit)
    return result


def align(unit, quotes):
    if not unit.get("shared") or not isinstance(quotes, list):
        return unit
    chosen = [pair for pair in unit["citations"] if any(
        isinstance(q, dict) and q.get("citation") == f"[{pair[0]}/{pair[1]}]" for q in quotes)]
    return dict(unit, citations=chosen) if chosen else unit


def coverage(units, claims):
    groups = {}
    for unit, claim in zip(units, claims):
        if unit.get("shared"):
            groups.setdefault(unit["sentence_id"], []).append((unit, claim))
    for group in groups.values():
        if all(c["supported"] for _, c in group):
            required = {f"[{p}/{k}]" for p,k in group[0][0]["citations"]}
            used = {q["citation"] for _,c in group for q in c["quotes"]}
            if required != used:
                raise ValueError("Shared sentence contains an unused citation; check all clauses")


def repair_context(audit):
    return [{"id": c["id"], "text": c["text"],
             "operation": "keep" if c["supported"] else "repair or remove",
             "citations": [q["citation"] for q in c.get("quotes", [])]}
            for c in audit.get("claims", [])]


CROSS_PAPER_SPLIT = re.compile(
    r"[；;。]\s*|[，,]\s*(?:而(?![非且])|但(?:是)?|相比之下|反观|相比而言)\s*"
    r"|[，,]\s*(?=(?:两者|二者|双方|两篇(?:论文)?|各篇(?:论文)?|它们|both\b))",
    re.I,
)
JOINT_SUBJECT = re.compile(
    r"^(?:(?:两者|二者|双方|两篇(?:论文)?|各篇(?:论文)?|它们)(?:均|都|共同)?|both(?:\s+papers?)?)\s*",
    re.I,
)
JOINT_HINT = re.compile(
    r"(?:两者|二者|双方|两篇(?:论文)?|各篇(?:论文)?|它们)(?:均|都|共同)|两者|二者|双方|\bboth\b",
    re.I,
)


def _alnum_key(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _paper_id(citation):
    match = re.match(r"^\[([^/\]]+)/", citation or "")
    return match.group(1) if match else ""


def _clause_tokens(clause):
    words = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", clause)
    keys = {}
    for w in words:
        keys.setdefault(_alnum_key(w), w)
    for a, b in zip(words, words[1:]):
        keys.setdefault(_alnum_key(a + b), f"{a} {b}")
    return keys


def _matched_quotes(clause, paper_keys):
    tokens = _clause_tokens(clause)
    return [i for i, key in enumerate(paper_keys) if key and key in tokens]


def decompose_attributed(text, quotes):
    """Split a multi-paper claim into paper-attributed atomic clauses for 1-to-1 NLI review.

    Quotes belonging to the same paper (e.g. Top-2 complementary passages) are grouped under
    that paper's attribution. Single-paper clauses route exclusively to their own paper's
    quotes; joint-quantifier clauses (e.g. '两者均避免直接更新权重') expand to one clause
    per distinct cited paper so every paper must individually support the shared claim.
    """
    clean_text = CITE.sub("", text or "").strip()
    if not clean_text or not isinstance(quotes, list) or len(quotes) < 2:
        return []
    groups = []
    by_pid = {}
    for idx, q in enumerate(quotes):
        pid = _paper_id(q.get("citation", ""))
        key = _alnum_key(pid)
        if pid and pid in by_pid:
            by_pid[pid]["quotes"].append(q)
        else:
            group = dict(pid=pid, key=key, quotes=[q], fallback=pid or f"paper{idx+1}")
            groups.append(group)
            if pid:
                by_pid[pid] = group
    if len(groups) < 2:
        return []
    paper_keys = [g["key"] for g in groups]
    if not any(paper_keys):
        return []

    # Preserve display names as written in the claim (e.g. Self-RAG, Reflexion).
    all_tokens = _clause_tokens(clean_text)
    labels = [all_tokens.get(g["key"], g["fallback"]) for g in groups]

    # Stage 1: split on explicit cross-paper punctuation/contrastive/joint boundaries.
    rough = [c.strip(" ，,；;。") for c in CROSS_PAPER_SPLIT.split(clean_text) if c.strip(" ，,；;。")]
    # Stage 2: also split comma-separated clauses when left and right sides belong to distinct papers.
    clauses = []
    for chunk in rough:
        parts = [p.strip(" ，,；;。") for p in re.split(r"[，,]\s*", chunk) if p.strip(" ，,；;。")]
        if len(parts) > 1:
            merged = [parts[0]]
            for part in parts[1:]:
                prev_m = set(_matched_quotes(merged[-1], paper_keys))
                curr_m = set(_matched_quotes(part, paper_keys))
                if prev_m and curr_m and not (prev_m & curr_m):
                    merged.append(part)
                else:
                    merged[-1] = merged[-1] + "，" + part
            clauses.extend(merged)
        else:
            clauses.append(chunk)

    units = []
    for clause in clauses:
        matched = _matched_quotes(clause, paper_keys)
        if len(matched) == 1 and not JOINT_HINT.search(clause):
            idx = matched[0]
            units.append(dict(text=clause, quotes=list(groups[idx]["quotes"]),
                              paper_id=groups[idx]["pid"], kind="single"))
        elif not matched and JOINT_SUBJECT.search(clause):
            predicate = JOINT_SUBJECT.sub("", clause).strip(" ，,")
            if len(predicate) >= 2:
                for idx, group in enumerate(groups):
                    units.append(dict(text=f"{labels[idx]} {predicate}", quotes=list(group["quotes"]),
                                      paper_id=group["pid"], kind="joint_expanded"))
            else:
                units.append(dict(text=clause, quotes=list(quotes), paper_id="", kind="multi"))
        else:
            chosen = [q for i in matched for q in groups[i]["quotes"]] if matched else list(quotes)
            units.append(dict(text=clause, quotes=chosen, paper_id="", kind="multi"))
    return units
