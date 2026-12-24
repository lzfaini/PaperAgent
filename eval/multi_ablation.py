"""Frozen-source paired ablation. No cloud calls."""
import hashlib
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from pipeline.research import Supervisor, MODEL, TEXT, schema, ollama
from pipeline.usage import summarize_usage
from pipeline import nli
from retrieval.child_dense import local

ROOT=Path("benchmarks/multi-v3/fixed")
PAIRS=[(21,71),(26,61),(6,51),(31,16),(61,66),(26,76),(1,56),(81,86),(11,46),(6,36),
       (36,51),(1,6),(56,51),(41,46),(31,71),(16,71),(26,66),(61,76),(21,66),(86,91),
       (81,96),(1,96),(11,41),(36,56),(1,51),(56,96),(41,61),(76,66),(21,61),(6,56)]
TASK="用一句不超过90字的中文点名比较两篇论文的核心贡献或方法，各说明一个有原文依据的特点，禁止推测或评价优劣。"


def fixtures():
    chunks={r["chunk_id"]:r for r in map(json.loads,Path("corpus/chunks.jsonl").read_text(encoding="utf8").splitlines())}
    papers={}
    for r in map(json.loads,Path("eval/data/R.jsonl").read_text(encoding="utf8").splitlines()):
        k=int(r["id"][2:])
        if k%5!=1:
            continue
        cid=r["ground_truth_chunk_ids"][0]
        d=chunks[cid]
        assert r["support_quote"] in d["text"]
        papers[k]=dict(pid=d["paper_id"],cid=cid,quote=r["support_quote"])
    return chunks, papers


def timed(fn, sup):
    pos=len(sup.calls)
    start=time.perf_counter()
    value=fn()
    return dict(result=value,seconds=round(time.perf_counter()-start,4),usage=summarize_usage(sup.calls[pos:]))


def experiment(i, cards, chunks):
    s=Supervisor(SimpleNamespace(chunks=chunks),model=ollama)
    s.calls=[]
    question="比较 "+" 和 ".join(x["pid"] for x in cards)+" 的核心贡献或方法差异。"
    s.question=question
    row=dict(question=question,cards=cards)
    def readers(parallel):
        def read(c):
            d=dict(chunks[c["cid"]],text=c["quote"])
            return s.read(c["pid"],[d],question)
        if parallel:
            with ThreadPoolExecutor(max_workers=2) as pool:
                return list(pool.map(read,cards))
        return [read(c) for c in cards]

    def draft(multi):
        data=dict(question=question,evidence=cards)
        if multi:
            if not all(row["parallel"]["result"]):
                return ""
            data["notes"]=[d["finding"] for d in row["parallel"]["result"]]
        return s.model("Comparison",TASK,data,schema(text=TEXT))["text"]

    for arm in (["direct","multi"] if i%2 else ["multi","direct"]):
        if arm=="multi":
            order=["parallel","serial"] if i%2 else ["serial","parallel"]
            for mode in order:
                row[mode]=timed(lambda:readers(mode=="parallel"),s)
        row[arm]=timed(lambda:draft(arm=="multi"),s)
    claims=[(row[a]["result"],[0,1]) for a in ["direct","multi"]]
    # Same frozen draft before and after the gate. No rewriting or extra facts.
    row["review"]=timed(lambda:s.review(claims[1:],cards),s)
    row["usage"]=summarize_usage(s.calls)
    return row


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    chunks,papers=fixtures()
    digest=next(m["digest"] for m in local("tags")["models"] if m["name"]==MODEL)
    files=[Path(__file__),Path("pipeline/research.py"),Path("corpus/chunks.jsonl"),Path("eval/data/R.jsonl")]
    config=dict(model=MODEL,digest=digest,nli=nli.REV,pairs=PAIRS,
                hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    manifest=ROOT/"manifest.json"
    value=json.dumps(config,indent=2)
    if manifest.exists() and manifest.read_text()!=value:
        raise ValueError("Use a new run directory")
    manifest.write_text(value)
    nli.score("A model learns.","A model learns.")
    ollama("Warmup","输出OK",{},schema(text=TEXT))
    for i,pair in enumerate(PAIRS,1):
        path=ROOT/f"{i:02}.json"
        if path.exists():
            continue
        row=experiment(i,[papers[k] for k in pair],chunks)
        path.write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding="utf8")
        print(i,row["usage"]["total_tokens"],row["review"]["result"]["claims"][0]["supported"],flush=True)


if __name__=="__main__":
    main()
