"""Offline paired scoring. No model calls. Audit notes apply only to the saved answers."""
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from statistics import mean,median


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def score(row, targets, chunks):
    answer = row.get("answer","").split("## 原文摘录")[0].split("\n\n参考文献\n")[0]
    markers = set(map(int,re.findall(r"\[(\d+)\]",answer)))
    refs = {r["number"]:r for r in row.get("references",[])}
    ids, papers, linked = set(), set(), 0
    for n in markers:
        ref = refs.get(n)
        if not ref or not ref["chunk_ids"]:
            continue
        if all(chunks.get(c)==ref["paper_id"] for c in ref["chunk_ids"]):
            linked += 1
            ids.update(ref["chunk_ids"])
            papers.add(ref["paper_id"])
    matched = set(targets)&papers
    usage=row["usage"]
    return dict(linked=linked, markers=len(markers), papers=len(matched),
                exact=len(ids & set(targets.values())), dual=len(matched)==2,
                tokens=usage["total_tokens"], calls=usage["call_count"], seconds=row["seconds"])


def aggregate(rows):
    ts=sorted(x["seconds"] for x in rows)
    return dict(n=len(rows),dual=sum(x["dual"] for x in rows), papers=sum(x["papers"] for x in rows),
                linked=sum(x["linked"] for x in rows),markers=sum(x["markers"] for x in rows),
                exact=sum(x["exact"] for x in rows),
                avg_tokens=mean(x["tokens"] for x in rows),avg_calls=mean(x["calls"] for x in rows),
                avg_seconds=mean(ts),p50=median(ts),p95=ts[math.ceil(.95*len(ts))-1])


def main(folder):
    manifest=load(folder/"manifest.json")
    for path in [Path("corpus/chunks.jsonl"),Path("eval/data/R.jsonl")]:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest["sha256"][path.name]
    chunks={r["chunk_id"]:r["paper_id"] for r in map(json.loads,Path("corpus/chunks.jsonl").read_text(encoding="utf8").splitlines())}
    gold={int(r["id"][2:]):r["ground_truth_chunk_ids"][0] for r in map(json.loads,Path("eval/data/R.jsonl").read_text(encoding="utf8").splitlines())}
    results={}
    for i,(_,left,right) in enumerate(manifest["cases"],1):
        targets={chunks[gold[k]]:gold[k] for k in [left,right]}
        a,b=[load(folder/f"{i}{arm}.json") for arm in "AB"]
        assert a["question"]==b["question"] and len(targets)==2
        for arm,r in zip("AB",[a,b]):
            assert arm==r["arm"]
            assert all(c["model"]==manifest["model"] for c in r["usage"]["calls"])
            assert r["usage"]["reported_calls"] + r["usage"].get("failed_calls", 0) == r["usage"]["call_count"]
            results[f"{i}{arm}"]=score(r,targets,chunks)
    paired=[str(i) for i in range(1,len(manifest["cases"])+1) if all(results[f"{i}{x}"]["dual"] for x in "AB")]
    metrics=dict(rows=results,paired_dual=paired)
    for arm in "AB":
        metrics[arm]=aggregate([r for k,r in results.items() if k.endswith(arm)])
        if paired:
            metrics[arm]["paired"]=aggregate([results[k+arm] for k in paired])
    (folder/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf8")
    print(json.dumps({k:v for k,v in metrics.items() if k!="rows"}))


if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path("benchmarks/research-v2"))
