"""Frozen R100 development policy. Preserve base order and IDs until scoring."""
from retrieval.adaptive import plan

LIMITS = {"high":8, "medium":28, "low":28}
WEIGHT = 0.25


def select(candidates, top_k):
    level,_=plan(candidates)
    return candidates[:max(top_k,LIMITS[level])],level
