"""Recompute paired metrics from reviewed terminal answers. No API calls."""
import json
from pathlib import Path
from statistics import mean

root = Path("benchmarks/trusted-v1")


def read(name):
    return json.loads((root / (name + ".json")).read_text(encoding="utf8"))


def summarize(version):
    rows = []
    labels = read("review")
    for case in paired:
        name = case + "-" + version
        row = read(name)
        review = labels[name]
        usage = row["usage"]
        assert usage["reported_calls"] == usage["call_count"]
        assert set(row["citations"]) == set(review["support"])
        rows.append(dict(case=case, seconds=row["seconds"], tokens=usage["total_tokens"],
                         calls=usage["call_count"], action=row["action"],
                         gold_hit=bool(set(row["gold"]) & set(row["citations"])),
                         **review))
    answers = [r for r in rows if r["support"]]
    citations = [v for r in rows for v in r["support"].values()]
    def ratio(values):
        return dict(n=sum(values), total=len(values), rate=mean(values) if values else None)
    return dict(seconds=mean(r["seconds"] for r in rows),
                tokens=mean(r["tokens"] for r in rows),
                calls=sum(r["calls"] for r in rows),
                citation_support=ratio(citations),
                unsupported_answers=ratio([r["unsupported"] for r in answers]),
                refusals=ratio([r["refusal"] for r in rows]),
                completion=ratio([r["complete"] for r in rows]),
                gold_hit=ratio([r["gold_hit"] for r in rows]), rows=rows)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=root)
    root = parser.parse_args().root
    ids = read("manifest")["ids"]
    paired = [i for i in ids if all((root/f"{i}-{v}.json").exists() for v in ("before","after"))]
    assert paired, "No complete pairs"
    result = {v: summarize(v) for v in ("before", "after")}
    failures = []
    for f in sorted((root/"failures").glob("R-*.json")):
        d = json.loads(f.read_text(encoding="utf8"))
        failures.append(dict(file=f.name, seconds=d["seconds"], version=d["version"],
                             reported_tokens=d["usage"]["total_tokens"],
                             missing_calls=d["usage"]["call_count"]-d["usage"]["reported_calls"]))
    for version, stats in result.items():
        extra = [f for f in failures if f["version"] == version]
        stats["failures"] = extra
        runs = [read(f.stem) for f in root.glob(f"R-*-{version}.json")]
        stats["unpaired"] = [r["id"] for r in runs if r["id"] not in paired]
        stats["missing"] = [i for i in ids if i not in {r["id"] for r in runs}]
        stats["observed_tokens"] = sum(r["usage"]["total_tokens"] for r in runs) + sum(r["reported_tokens"] for r in extra)
        stats["observed_seconds"] = sum(r["seconds"] for r in runs) + sum(r["seconds"] for r in extra)
    (root / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    for v, stats in result.items():
        print(v, {k: val for k, val in stats.items() if k != "rows"})
