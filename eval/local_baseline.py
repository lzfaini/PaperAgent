"""Local R100. Uses the original query, exact annotated chunks and no paid judge."""
import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

from eval.compare_hybrid_fusion import paper_split, SEED
from eval.datasets import read_jsonl
from pipeline.observability import enqueue, event, flush, now
from retrieval.config import RetrievalConfig
from retrieval.hybrid_search import HybridSearcher
from retrieval.rerank import blend_ranks, rerank, passage_with_context
from retrieval.sparse_index import tokenize
from retrieval.query import english_sparse_query
from rank_bm25 import BM25Okapi

WEIGHTS = [0.5, 0.25, 0, 0.75, 1]


def measure(rank, gold):
    target = set(gold)
    gains = [1/math.log2(i+2) for i, cid in enumerate(rank[:5]) if cid in target]
    ideal = sum(1/math.log2(i+2) for i in range(min(5, len(target))))
    return {"hit5": int(bool(gains)), "recall5": len(gains)/len(target), "ndcg5": sum(gains)/ideal}


def evaluate(row, search, bm25, ids, mode):
    query = row["query"]
    lexical = row["lexical"]
    started = time.perf_counter()
    if mode == "sparse":
        def ranking(q):
            hits = zip(ids, bm25.get_scores(tokenize(q)))
            return [cid for cid,score in sorted(hits, key=lambda x:(-x[1],x[0])) if score>0][:20]
        ranks = {"bm25": ranking(query), "bm25_en": ranking(lexical)}
    else:
        candidates = search.candidates(query, sparse_query=lexical)
        initial = [x["chunk_id"] for x in candidates]
        ranks = {"hybrid": initial}
        for channel in ("dense","sparse"):
            key = channel+"_score"
            items = [x for x in candidates if x[key] is not None]
            ranks[channel] = [x["chunk_id"] for x in sorted(items,key=lambda x:(-x[key],x["chunk_id"]))]
        if mode == "full":
            pairs = [(x["chunk_id"],passage_with_context(x)) for x in candidates]
            scores = rerank(lexical,pairs,len(pairs),cache_dir=search.config.cache_dir)
            for w in WEIGHTS:
                ranks[f"blend-{w}"] = [cid for cid,_ in blend_ranks(initial,dict(scores),w)]
    return {"id":row["id"],"query":query,"lexical":lexical,"gold":row["gold"],"split":row["split"],
            "ms":round((time.perf_counter()-started)*1000,2),"ranks":ranks,
            "metrics":{k:measure(r,row["gold"]) for k,r in ranks.items()}}


def summary(cases):
    return {k:{m:statistics.mean(c["metrics"][k][m] for c in cases)
               for m in ("hit5","recall5","ndcg5")} for k in cases[0]["ranks"]}


def save(path,data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2))
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["sparse","hybrid","full"])
    p.add_argument("--output",type=Path,default=Path("eval/results/bilingual"))
    p.add_argument("--publish",action="store_true")
    args=p.parse_args()
    out=args.output/args.mode
    out.mkdir(exist_ok=True,parents=True)
    data=Path("eval/data/R.jsonl")
    rows=[dict(x,gold=x["ground_truth_chunk_ids"]) for x in read_jsonl(data)]
    translations=Path("eval/r100_en.json")
    en=json.loads(translations.read_text())
    for row in rows:
        row["lexical"]=english_sparse_query(row["query"],en[row["id"]])
    split=paper_split(rows)
    cfg=RetrievalConfig(cache_dir=Path(".cache/models"),batch_size=4)
    search=HybridSearcher(cfg)
    ids=list(search.chunks)
    assert len(rows)==len(split)==100 and all(set(r["gold"])<=set(ids) and r["gold"] for r in rows)
    sources=[data,translations,cfg.chunks_path,Path(__file__),Path("retrieval/hybrid_search.py"),Path("retrieval/rerank.py"),
             Path("retrieval/sparse_index.py"),Path("retrieval/fuse.py"),Path("retrieval/config.py"),
             Path("eval/compare_hybrid_fusion.py")]
    if args.mode!="sparse":
        sources += [cfg.dense_index_path,cfg.sparse_index_path,cfg.dense_ids_path,cfg.manifest_path]
    digest=hashlib.sha256(b"".join(f.read_bytes() for f in sources)).hexdigest()
    stamp=out/"identity.json"
    if stamp.exists() and json.loads(stamp.read_text())["sha256"]!=digest:
        raise ValueError("Inputs changed. Use a fresh --output directory.")
    save(stamp,dict(sha256=digest,seed=SEED,mode=args.mode))
    bm25=BM25Okapi([tokenize(search.chunks[c]["text"]) or ["__empty__"] for c in ids]) if args.mode=="sparse" else None
    report={"seed":SEED,"mode":args.mode,"sha256":digest,"gold":"binary original R100 annotations, no judge","lexical":"frozen English translations"}
    for group in ("development","validation"):
        cases=[]
        for row in rows:
            if split[row["id"]]!=group:continue
            path=out/(row["id"]+".json")
            if not path.exists():
                save(path,evaluate(dict(row,split=group),search,bm25,ids,args.mode))
            cases.append(json.loads(path.read_text()))
            if len(cases)%5==0: print(group,len(cases),flush=True)
        assert len(cases)==50
        metrics=summary(cases)
        if args.mode=="full" and group=="development":
            report["selected"]=max([f"blend-{w}" for w in WEIGHTS],key=lambda k:(metrics[k]["recall5"],metrics[k]["ndcg5"]))
            save(out/"selection.json",dict(chosen=report["selected"],development=metrics))
        system=report.get("selected","hybrid" if args.mode=="hybrid" else "bm25")
        report[group]=dict(count=len(cases),metrics=metrics,p50_ms=statistics.median(c["ms"] for c in cases),
            p95_ms=sorted(c["ms"] for c in cases)[47],misses=[c["id"] for c in cases if not c["metrics"][system]["hit5"]])
        print(group,metrics,flush=True)
    save(out/"report.json",report)
    if args.publish:
        import uuid
        tid=uuid.uuid4().hex
        batch=[event("trace-create",dict(id=tid,name="PaperAgent.R100."+args.mode,timestamp=now(),
            metadata={"digest":digest,"n":50,"split":"validation","selected":system}))]
        for k,metrics in report["validation"]["metrics"].items():
            for name,value in metrics.items():
                batch.append(event("score-create",dict(id=uuid.uuid4().hex,traceId=tid,name=k+"-"+name,value=value)))
        enqueue(batch)
        print("trace",tid)
        flush()


if __name__=="__main__":
    main()
