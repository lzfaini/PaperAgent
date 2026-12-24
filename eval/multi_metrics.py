"""Recompute paired statistics from saved outputs, without a model call."""
import json
from statistics import mean, median
from eval.multi_ablation import ROOT,PAIRS,fixtures


def load(folder,i):
    return json.loads((folder/f"{i:02}.json").read_text(encoding="utf8"))


def summary(rows,arms):
    secs=[sum(r[k]["seconds"] for k in arms) for r in rows]
    tokens=[sum(r[k]["usage"]["total_tokens"] for k in arms) for r in rows]
    return dict(n=len(rows),mean_seconds=round(mean(secs),3),mean_tokens=round(mean(tokens),1),
                p50=round(median(secs),3),p95=sorted(secs)[-1-len(secs)//20],total_tokens=sum(tokens))


def variant(rows,arm="multi"):
    selected=[r for r in rows if r[arm]["result"].strip()]
    keys=["direct"] if arm=="direct" else ["parallel","multi"]
    out=dict(generated=len(selected),attempts=summary(rows,keys))
    if arm=="multi":
        kept=[r for r in selected if r["review"]["result"]["claims"][0]["supported"]]
        out.update(retained=len(kept),read_ok=sum(bool(c) for r in rows for c in r["parallel"]["result"]),
                   including_review=summary(rows,keys+["review"]),
                   paired={k:summary(selected,a) for k,a in [("direct",["direct"]),("multi",keys)]} if selected else {})
    return out


def main():
    chunks,papers=fixtures()
    rows=[load(ROOT,i) for i in range(1,len(PAIRS)+1)]
    for r,pair in zip(rows,PAIRS):
        assert r["cards"]==[papers[k] for k in pair]
        for key in ["serial","parallel"]:
            for card,ref in zip(r[key]["result"],r["cards"]):
                assert not card or all(card[k]==v for k,v in ref.items())
    stats=dict(direct=variant(rows,"direct"), multi=variant(rows),
               serial=summary(rows,["serial"]),parallel=summary(rows,["parallel"]),
               parallel_faster=sum(r["parallel"]["seconds"]<r["serial"]["seconds"] for r in rows),
               matching_readers=sum(all((a or {}).get("finding")== (b or {}).get("finding")
                   for a,b in zip(r["serial"]["result"],r["parallel"]["result"])) for r in rows))
    folder=ROOT.parent/"scoped"
    if (folder/"30.json").exists():
        scoped=[load(folder,i) for i in range(1,31)]
        for s,r in zip(scoped,rows):
            assert s["cards"]==r["cards"] and s["question"]==r["question"]
            s["direct"]=r["direct"]
        stats["scoped"]=variant(scoped)
    (ROOT.parent/"metrics.json").write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats))


if __name__=="__main__":
    main()
