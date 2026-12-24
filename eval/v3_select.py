"""Replay rank-only fusion on development papers. No model inference or validation tuning."""
from pathlib import Path
import json, math, itertools

ROOT=Path("benchmarks/rerank-v3")


def evaluate(rows,order,limits,weight):
    hits=cost=ndcg=0
    for r in rows:
        initial=r["ranks"]["base"][:limits[r["stats"]["level"]]]
        positions={cid:i for i,cid in enumerate(initial,1)}
        ranked=[c for c in order[r["id"]] if c in positions]
        assert len(ranked)==len(initial)
        score={cid:(1-weight)/(5+i)+weight/(5+positions[cid]) for i,cid in enumerate(ranked,1)}
        final=sorted(score,key=lambda c:(-score[c],c))
        if weight==0.5 and len(initial)==len(r["ranks"]["base"]):
            assert final==r["ranks"]["baseline_ce"]
        assert len(r["gold"])==1
        for i,cid in enumerate(final[:5]):
            if cid in r["gold"]:
                hits+=1
                ndcg+=1/math.log2(2+i)
        cost+=len(initial)
    return dict(limits=limits,weight=weight,hits=hits,ndcg=round(ndcg/len(rows),5),pairs=cost)


def main():
    rows=[json.loads(f.read_text(encoding="utf8")) for f in sorted(Path("benchmarks/adaptive/runs").glob("R-*.json"))]
    dev=[r for r in rows if r["split"]=="development"]
    assert len(dev)==50
    order=json.loads((ROOT/"order.json").read_text())
    baseline=evaluate(dev,order,dict(high=40,medium=40,low=40),0.5)
    grid=[evaluate(dev,order,dict(high=a,medium=b,low=c),w)
          for a,b,c in itertools.combinations_with_replacement([8,12,16,20,24,28,32,40],3)
          for w in [0.25,0.5]]
    eligible=[p for p in grid if p["pairs"]<=baseline["pairs"]*.7]
    best=max(eligible,key=lambda p:(p["hits"],p["ndcg"],-p["pairs"]))
    print(baseline,best)
    (ROOT/"selection.json").write_text(json.dumps(dict(baseline=baseline,selected=best,grid=grid),indent=2))


if __name__=="__main__":
    main()
