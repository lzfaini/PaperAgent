from collections import Counter
from eval.v5_cases import cases
from eval.v5_judge import units
from eval.v5_report import metrics


def test_v5_set():
    rows = cases()
    assert Counter(r["category"] for r in rows) == dict(
        correct=20, citation=15, contradiction=15, neutral=15, number=15, mixed=15, scope=5)
    assert len({r["id"] for r in rows}) == len({r["answer"] for r in rows}) == 100
    for r in rows:
        assert len(units(r["answer"],True)) == len(r["expected"])
        assert "降幅超过50%" not in r["answer"]


def test_abstention_not_repair():
    row = dict(expected=[True,False],category="mixed")
    skip = dict(keep=False,ms=0,tokens=0)
    counts = metrics([row],[[skip]])["counts"]
    assert counts["detected"]==1 and not counts["mixed_fixed"] and not counts["released"]
    counts = metrics([row],[[dict(skip,keep=True),skip]])["counts"]
    assert counts["mixed_fixed"]==counts["retained"]==counts["clean"]==1
