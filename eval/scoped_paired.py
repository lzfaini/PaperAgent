"""Paired CPU validation, independent forward passes. Reuse only first-stage IDs."""
import json
import time
from pathlib import Path
from eval.scoped_select import ROOT
from retrieval.scoped_budget import CAP,RESERVE,WEIGHT,select
from retrieval.config import RetrievalConfig
from retrieval.hybrid_search import HybridSearcher


def main():
    folder=ROOT/"paired"
    folder.mkdir(exist_ok=True)
    policy=json.loads((ROOT/"selection.json").read_text())["best"]
    assert [policy[k] for k in ("cap","reserve","weight")]==[CAP,RESERVE,WEIGHT]
    home=Path.home()/"PaperAgent"
    search=HybridSearcher(RetrievalConfig(corpus_dir=home/"corpus",cache_dir=home/".cache/models"))
    titles={d["paper_id"]:d["title"] for d in search.chunks.values()}
    rows=[r for r in json.loads(Path("benchmarks/advanced/runs.json").read_text()) if r["split"]=="validation"]
    assert len(rows)==50
    search.rerank_candidates("evaluation",[dict(d,rrf_score=1) for d in list(search.chunks.values())[:8]],5)
    for i,r in enumerate(rows):
        rid=r["id"]
        path=folder/(rid+".json")
        if path.exists():
            assert json.loads(path.read_text())["policy"]==policy
            continue
        cache=json.loads(Path(f"benchmarks/adaptive/runs/{rid}.json").read_text())
        base=[dict(search.chunks[cid],rrf_score=1) for cid in r["runs"]["hybrid"]["ids"]]
        # Rehydrate the V3 gate only if no unique paper with enough candidates.
        from retrieval.scoped_budget import pick,target
        if pick(base,target(r["query"],titles),CAP,RESERVE) is None:
            base=search.candidates(r["query"],sparse_query=r["lexical"])
            assert [d["chunk_id"] for d in base]==cache["ranks"]["base"]
        result=dict(id=rid,policy=policy,query=r["query"],gold=r["gold"])
        for arm in (["A","B"] if i%2==0 else ["B","A"]):
            t=time.perf_counter()
            pool,mode,w=(base,"full",0.5) if arm=="A" else select(base,r["query"],titles,5)
            out=search.rerank_candidates(r["lexical"],pool,5,retrieval_weight=w)
            result[arm]=dict(ms=1000*(time.perf_counter()-t),pairs=len(pool),mode=mode,ids=[d["chunk_id"] for d in out])
        temp=path.with_suffix(".tmp")
        temp.write_text(json.dumps(result))
        temp.replace(path)
        if i%5==0:
            print(i+1,round(result["A"]["ms"]),round(result["B"]["ms"]),flush=True)


if __name__=="__main__":
    main()
