"""Offline multilingual NLI. Scores never override a failed citation or LLM review."""
import os
import threading
import time
from functools import lru_cache
from pathlib import Path

from pipeline.citations import CITATION_PATTERN

REV = "0a71e92a985b6e1ad1828cf67ce9c459639c1dca"
MODEL = Path.home() / "antigravity-runtime" / "nli" / REV
LOCK = threading.Lock()
THRESHOLD = 0.85


@lru_cache(maxsize=1)
def load():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL), local_files_only=True, use_safetensors=True).eval()
    labels = [model.config.id2label[i].lower() for i in range(3)]
    if set(labels) != {"entailment", "neutral", "contradiction"}:
        raise ValueError("Unexpected NLI labels")
    return tokenizer, model, labels


def score(premise, hypothesis):
    import torch
    with LOCK, torch.inference_mode():
        tokenizer, model, labels = load()
        batch = tokenizer(premise, hypothesis, return_tensors="pt", truncation=False)
        if batch["input_ids"].shape[1] > 512:
            return {"status": "too_long"}
        probs = model(**batch).logits[0].softmax(-1)
        if not torch.isfinite(probs).all():
            raise ValueError("invalid NLI scores")
        return {"status": "ok", "label": labels[probs.argmax().item()],
                "scores": dict(zip(labels, probs.tolist()))}


def _distinct_source_count(quotes, atomic_mod):
    if not quotes:
        return 0
    pids = [atomic_mod._paper_id(q.get("citation", "")) for q in quotes]
    return len(set(pids)) if all(pids) else len(quotes)


def review(audit):
    mode = os.getenv("PAPERAGENT_NLI", "off")
    if mode not in ("observe", "guard"):
        return
    from pipeline import atomic

    multi_guard = os.getenv("PAPERAGENT_NLI_MULTI_GUARD", "0") == "1"
    atomic_multi = os.getenv("PAPERAGENT_NLI_ATOMIC", "1") != "0"
    start = time.perf_counter()
    stats = audit["nli"] = dict(mode=mode, revision=REV, threshold=THRESHOLD, checked=0, blocked=0,
                                advisory=0, atomic_multi=atomic_multi, multi_quote_guard=multi_guard)
    for claim in audit["claims"]:
        if not claim.get("quotes") or not claim["supported"] or claim["kind"] != "paper":
            continue
        hypothesis = CITATION_PATTERN.sub("", claim["text"]).strip()
        distinct_sources = _distinct_source_count(claim["quotes"], atomic)
        if distinct_sources > 1 and atomic_multi:
            units = atomic.decompose_attributed(hypothesis, claim["quotes"])
            if any(_distinct_source_count(u["quotes"], atomic) == 1 for u in units):
                unit_results = []
                blocked_unit = None
                advisory_hit = False
                failed = False
                for u in units:
                    premise = "\n".join(q["quote"] for q in u["quotes"])
                    try:
                        res = score(premise, u["text"])
                    except Exception as exc:
                        stats["error"] = type(exc).__name__
                        failed = True
                        break
                    entry = dict(text=u["text"], paper_id=u["paper_id"], kind=u["kind"], **res)
                    unit_results.append(entry)
                    if res["status"] != "ok":
                        continue
                    stats["checked"] += 1
                    is_contra = (res["label"] == "contradiction"
                                 and res["scores"]["contradiction"] >= THRESHOLD)
                    if mode == "guard" and is_contra:
                        if _distinct_source_count(u["quotes"], atomic) == 1 or multi_guard:
                            blocked_unit = entry
                        else:
                            entry["advisory"] = "multi_quote_contradiction_not_blocked"
                            advisory_hit = True
                            stats["advisory"] += 1
                claim["nli"] = dict(status="error" if failed else "ok", mode="atomic", units=unit_results)
                if advisory_hit:
                    claim["nli"]["advisory"] = "multi_quote_contradiction_not_blocked"
                if failed:
                    break
                if blocked_unit is not None:
                    label = blocked_unit["paper_id"] or "multi"
                    claim.update(
                        supported=False,
                        reason=f"NLI contradiction ({label}): check '{blocked_unit['text']}' against its exact quote",
                    )
                    stats["blocked"] += 1
                continue
        premise = "\n".join(q["quote"] for q in claim["quotes"])
        try:
            result = score(premise, hypothesis)
        except Exception as exc:
            stats["error"] = type(exc).__name__
            break  # preserve V2 checks when local inference is unavailable
        claim["nli"] = result
        if result["status"] != "ok":
            continue
        stats["checked"] += 1
        if (mode == "guard" and result["label"] == "contradiction"
                and result["scores"]["contradiction"] >= THRESHOLD):
            # Cross-paper multi-quote concatenation causes false positives on contrastive/negation claims.
            if distinct_sources > 1 and not multi_guard:
                claim["nli"] = {**result, "advisory": "multi_quote_contradiction_not_blocked"}
                stats["advisory"] += 1
            else:
                claim.update(supported=False, reason="NLI contradiction: check the claim against its exact quote")
                stats["blocked"] += 1
    stats["ms"] = round((time.perf_counter() - start) * 1000)
