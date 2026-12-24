"""Paid, serial, paired benchmark. No reference passage is supplied to the model."""
import argparse
import json
import os
import time
from pathlib import Path
from agent import AgentState
from config import load_config
from pipeline.orchestrator import ResearchPipeline
from pipeline.observability import flush
from retrieval.hybrid_search import HybridSearcher
from retrieval.config import RetrievalConfig

IDS = ["R-012", "R-009", "R-022", "R-083"]
ROOT = Path("eval/results/harness-v3")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paid", action="store_true", required=True)
    p.add_argument("--first", action="store_true")
    p.add_argument("--trusted-ab", action="store_true")
    p.add_argument("--output", type=Path, default=ROOT)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases = {r["id"]:r for r in map(json.loads,Path("eval/data/R.jsonl").read_text().splitlines())}
    cfg = dict(load_config(),model="qwen/qwen3.8-max",online_enabled=False,temperature=0,
               qwen_enable_thinking=False)
    if args.trusted_ab:
        import hashlib
        base = Path.home() / "PaperAgent"
        retrieval = RetrievalConfig(cache_dir=base/".cache/models", corpus_dir=base/"corpus")
        manifest = dict(model=cfg["model"], temperature=0, thinking=False, harness=True,
                        ids=IDS, retrieval=vars(retrieval),
                        hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest()
                                for f in [base/"corpus/chunks.jsonl",Path("eval/data/R.jsonl"),
                                          Path("pipeline/stages.py"),Path("pipeline/trusted.py"),
                                          Path("pipeline/nli.py"),Path("pipeline/atomic.py")]},
                        atomic=os.getenv("PAPERAGENT_ATOMIC","1"), nli=os.getenv("PAPERAGENT_NLI","off"))
        path = args.output/"manifest.json"
        data = json.dumps(manifest, default=str, indent=2)
        if path.exists() and path.read_text()!=data or not path.exists() and any(args.output.iterdir()):
            raise ValueError("Use a fresh directory for changed settings")
        path.write_text(data)
    else:
        retrieval = RetrievalConfig(cache_dir=Path(".cache/models"))
    search = HybridSearcher(retrieval)
    search.search("language model evaluation",top_k=1)
    for i,qid in enumerate(IDS):
        row = cases[qid]
        for version in (["before","after"] if i%2==0 else ["after","before"]):
            if args.first and (i or version!="before"):
                continue
            dest = args.output/f"{qid}-{version}.json"
            if dest.exists():
                continue
            print("start",dest.name,flush=True)
            if args.trusted_ab:
                os.environ["PAPERAGENT_TRUSTED_RAG"]=str(int(version=="after"))
            config=dict(cfg,evidence_harness=args.trusted_ab or version=="after")
            pipeline=ResearchPipeline.with_native_provider(config,searcher=search)
            t=time.perf_counter()
            result=pipeline.run(row["query"],AgentState())
            elapsed=round(time.perf_counter()-t,2)
            tools=[dict(s.meta,ms=round(s.duration_ms),status=s.status,ids=[x["chunk_id"] for x in s.output])
                   for s in result.trace.stages if s.stage=="EvidenceTool"]
            selected=list(dict.fromkeys(result.citations))
            gold=row["ground_truth_chunk_ids"]
            info=dict(id=qid,version=version,question=row["query"],model=cfg["model"],seconds=elapsed,
                      trace=result.trace.turn_id,action=result.action,status=result.trace.status,
                      usage=result.usage,tools=tools,answer=result.answer,citations=selected,gold=gold,
                      reflect=[s.meta for s in result.trace.stages if s.stage=="Reflect"],
                      issues=[(s.stage,s.status) for s in result.trace.stages if s.status in {"degraded","error"}],
                      decision=[s.output.get("reason","") for s in result.trace.stages if s.stage=="Reflect" and isinstance(s.output,dict) and s.output.get("source")!="evidence_error"],
                      cited_text={x["chunk_id"]:x["text"] for x in result.evidence if x["chunk_id"] in selected},
                      reference=row["reference_answer"],quote=row["support_quote"])
            if args.trusted_ab:
                info["audits"] = [s.output.get("grounding_validation") for s in result.trace.stages
                                  if s.stage=="Generate" and isinstance(s.output,dict)]
            temp=dest.with_suffix(".tmp")
            temp.write_text(json.dumps(info,ensure_ascii=False,indent=2))
            temp.replace(dest)
            print(qid,version,result.trace.status,result.action,elapsed,result.usage["total_tokens"],len(tools),selected,flush=True)
            if result.usage["reported_calls"]!=result.usage["call_count"]:
                for c in result.usage["calls"]:
                    if c["input_tokens"] is None:
                        print(c["stage"],c.get("error_type"),c.get("http_status"),c.get("cause"))
                raise RuntimeError("No usage reported, stopping to check provider")
    try:
        flush()
    except Exception as exc:
        print("Telemetry queued",type(exc).__name__)


if __name__=="__main__":
    main()
