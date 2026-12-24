"""Local checks complement, but cannot replace, semantic entailment review."""
import os
import re
from decimal import Decimal
from pipeline.citations import CITATION_PATTERN


def enabled():
    return os.getenv("PAPERAGENT_TRUSTED_RAG") == "1"


FORMAT = (
    "For each supported cited unit include a quotes array inside its claim object. "
    'Example: "quotes":[{"citation":"[paper/chunk]","quote":"exact contiguous passage"}]. '
    "Cover every citation in that unit (collectively across clauses for shared citations), using only its own evidence text. "
    "Quote at least 12 characters including qualifiers, denominators and exact percentages. "
    "Reject irrelevant extra citations and any change to scope or comparison baseline. "
    "Uncited units need no quotes. For false give a short reason identifying the unsupported "
    "detail. Do not include deliberation. The final verdict must agree with supported. "
    "If a quote cannot be copied exactly, mark the claim unsupported.\n"
)


def clean(text):
    return " ".join(text.replace("\u00ad", "").replace("\u200b", "").split())


def inconsistent(claim):
    """Recognize explicit contradictory final verdicts, never flip a verdict."""
    reason = claim.get("reason") or ""
    if not isinstance(reason, str) or not reason.strip():
        return not claim["supported"] or not isinstance(reason, str)
    last = re.split(r"[.!?。！？\n]", reason.strip().rstrip(".!?。！？"))[-1].strip()
    verdict = (r"(?:the |this )?claim is (?:not supported|unsupported)|(?:该|此)?论断不受支持"
               if claim["supported"] else
               r"(?:the |this )?claim is (?:fully )?supported|(?:该|此)?论断(?:得到|获得)(?:了)?(?:证据)?支持")
    return bool(re.fullmatch(verdict, last, re.I))


def exact_excerpt(quote, source):
    """Disallow cutting into a numeric token, e.g. extracting 80% from 180%."""
    q, s = clean(quote), clean(source)
    if len(q) < 12:
        return False
    prefix = r"(?<![\d.+−-])" if q[0].isdigit() else ""
    suffix = r"(?!\d|\.\d)" if q[-1].isdigit() else ""
    return bool(re.search(prefix + re.escape(q) + suffix, s))


def percentages(text):
    text = text.replace("−", "-")
    number = r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)"
    values = re.findall(rf"(?<![\d.])({number})(?=\s*[%％])", text)
    values += re.findall(rf"百分之\s*({number})", text)
    return {Decimal(v) for v in values}


def verify(unit, quotes, sources):
    required = {f"[{p}/{c}]" for p, c in unit["citations"]}
    if not required:
        return []
    if not isinstance(quotes, list) or not quotes:
        return ["missing_quote"]
    matched = set()
    excerpts = []
    for pair in quotes:
        if not isinstance(pair, dict):
            return ["invalid_quote"]
        key, quote = pair.get("citation"), pair.get("quote")
        if not isinstance(key, str) or key not in required or key not in sources:
            return ["wrong_citation"]
        if not isinstance(quote, str) or not exact_excerpt(quote, sources[key]):
            return ["unverified_quote"]
        matched.add(key)
        excerpts.append(quote)
    if matched != required:
        return ["incomplete_coverage"]
    text = CITATION_PATTERN.sub("", unit["text"])
    errors = []
    if percentages(text) - set().union(*(percentages(q) for q in excerpts)):
        errors.append("unsupported_percentage")
    # Check the full source so a quote truncated just before "in X" cannot hide X.
    if re.search(r"所有输出(?:令牌|词元|tokens?)|all output tokens", text, re.I):
        for key in sorted(required):
            for scope in re.findall(r"all output tokens (?:in|within|of) ([A-Z][\w-]*)", clean(sources[key])):
                if not re.search(rf"{re.escape(scope)}\s*(?:集合|类别|类|组)?(?:中|内)?的?\s*所有输出"
                                 rf"|all output tokens (?:in|within|of) {re.escape(scope)}\b", text, re.I):
                    errors.append("missing_scope:" + scope)
    return sorted(set(errors))
