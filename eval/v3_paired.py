"""Time both CE arms with fresh predictions on identical frozen first-stage rankings."""
import json
import time
from pathlib import Path
from eval.v3_select import ROOT
from retrieval.budget_rerank import LIMITS, WEIGHT
from retrieval.config import RetrievalConfig
from retrieval.hybrid_search import HybridSearcher


def main():
    folder=ROOT/"paired"
    folder.mkdir(exist_ok=True)
    selected=json.loads((ROOT/"selection.json").read_text())["selected"]
    assert selected["limits"]==LIMITS and selected["weight"]==WEIGHT
    home=Path.home()/"PaperAgent"
    search=HybridSearcher(RetrievalConfig(corpus_dir=home/"corpus",cache_dir=home/".cache/models"))
    inputs=json.loads(Path("benchmarks/advanced/runs.json").read_text())
    assert len(inputs)==100
    search.rerank_candidates("evaluation",[dict(d,rrf_score=1) for d in list(search.chunks.values())[:8]],5)
    for i,r in enumerate(inputs):
        rid=r["id"]
        path=folder/(rid+".json")
        if path.exists():
            saved=json.loads(path.read_text())
            assert saved["policy"]==selected
            continue
        cache=json.loads(Path(f"benchmarks/adaptive/runs/{rid}.json").read_text())
        level=cache["stats"]["level"]
        assert cache["ranks"]["base"]==r["runs"]["hybrid"]["ids"]
        base=[dict(search.chunks[cid],rrf_score=1) for cid in cache["ranks"]["base"]]
        result=dict(id=rid,policy=selected,split=r["split"],gold=r["gold"],level=level)
        for arm in (["A","B"] if i%2==0 else ["B","A"]):
            pool=base if arm=="A" else base[:LIMITS[level]]
            start=time.perf_counter()
            scored=search.rerank_candidates(r["lexical"],pool,len(pool),retrieval_weight=0.5 if arm=="A" else WEIGHT)
            result[arm]=dict(ms=(time.perf_counter()-start)*1000,pairs=len(pool),
                             ids=[d["chunk_id"] for d in scored],scores={d["chunk_id"]:d["rerank_score"] for d in scored})
        temp=path.with_suffix(".tmp")
        temp.write_text(json.dumps(result))
        temp.replace(path)
        if i%5==0:
            print(i+1,round(result["A"]["ms"]),round(result["B"]["ms"]),flush=True)


if __name__=="__main__":
    main()
