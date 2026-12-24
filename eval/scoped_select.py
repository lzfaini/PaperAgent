import json,math
from pathlib import Path
from retrieval.scoped_budget import target,pick

ROOT=Path("benchmarks/rerank-v4")


def main():
    ROOT.mkdir(exist_ok=True)
    docs={x["chunk_id"]:x for x in map(json.loads,Path("corpus/chunks.jsonl").read_text(encoding="utf8").splitlines())}
    cat={d["paper_id"]:d["title"] for d in docs.values()}
    dev=[r for r in json.loads(Path("benchmarks/advanced/runs.json").read_text(encoding="utf8")) if r["split"]=="development"]
    assert len(dev)==50
    orders=json.loads(Path("benchmarks/rerank-v3/order.json").read_text())
    grid=[]
    for cap in [10,12,14,16,18,20,24,28,40]:
        for reserve in [0,2,4]:
            for w in [0.15,0.25,0.35,0.5]:
                hits=cost=ndcg=0
                for row in dev:
                    rid=row["id"]
                    prev=json.loads((Path("benchmarks/rerank-v3/paired")/(rid+".json")).read_text())
                    base=[docs[c] for c in row["runs"]["hybrid"]["ids"]]
                    short=pick(base,target(row["query"],cat),cap,reserve)
                    if short is None:
                        short=base[:prev["B"]["pairs"]]
                        weight=0.25
                    else:
                        weight=w
                    ids=[d["chunk_id"] for d in short]
                    order=[cid for cid in orders[rid] if cid in ids]
                    cost+=len(ids)
                    scores={cid:weight/(6+ids.index(cid))+(1-weight)/(6+i) for i,cid in enumerate(order)}
                    final=sorted(order,key=lambda c:(-scores[c],c))
                    for i,cid in enumerate(final[:5]):
                        if cid in row["gold"]:
                            hits+=1
                            ndcg+=1/math.log2(i+2)
                grid.append(dict(cap=cap,reserve=reserve,weight=w,hits=hits,pairs=cost,ndcg=ndcg/50))
    best=max((p for p in grid if p["pairs"]<=1598*.60),key=lambda p:(p["hits"],p["ndcg"],-p["pairs"]))
    print(best)
    (ROOT/"selection.json").write_text(json.dumps(dict(best=best,grid=grid),indent=2))


if __name__=="__main__":
    main()
