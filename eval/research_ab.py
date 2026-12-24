"""Paired, opt-in paid evaluation. Reference labels are never passed to either arm."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from agent import AgentState
from config import load_config
from local_env import load_local_env
from pipeline.orchestrator import ResearchPipeline
from pipeline.research import BAILIAN, Bailian, Supervisor
from pipeline.resilience import Harness, Breakers
from pipeline.usage import summarize_usage
from retrieval.config import RetrievalConfig
from retrieval.hybrid_search import HybridSearcher

ROOT = Path("benchmarks/research-v2")
CASES = [
    ("比较 Self-RAG 和 Toolformer 的核心机制。它们如何利用外部信息？",21,71),
    ("比较 LATS 和 Reflexion 的核心机制。它们分别如何改进智能体决策？",26,61),
    ("比较 WebArena 和 OSWorld 的核心贡献。两者支持的交互环境有何差别？",6,51),
    ("比较 AnyTool 和 ToolLLM 在工具使用方面的核心贡献。两者侧重点有何不同？",31,16),
]
SETTINGS = dict(PAPERAGENT_TRACE="0", PAPERAGENT_NLI="guard", PAPERAGENT_CONTEXT_V1="1",
                PAPERAGENT_HARNESS="1", PAPERAGENT_TRUSTED_RAG="1", PAPERAGENT_RETRIEVAL="hybrid",
                PAPERAGENT_ATOMIC="0")


def dump(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2), encoding="utf8")


def reflect_diagnostic(trace):
    """Extract sanitized Reflect and EvidenceTool diagnostics without raw text or secrets."""
    tools = [dict(tool=s.meta.get("tool"), status=s.status,
                  ids=[d["chunk_id"] for d in (s.output or []) if isinstance(d, dict) and "chunk_id" in d])
             for s in trace.stages if s.stage == "EvidenceTool"]
    reflect = []
    for s in trace.stages:
        if s.stage != "Reflect":
            continue
        out = s.output if isinstance(s.output, dict) else {}
        reflect.append(dict(
            status=s.status,
            action=out.get("action"),
            source=out.get("source"),
            reason=str(out.get("reason", ""))[:200],
            evidence_ids=list(out.get("evidence_ids", [])),
            isolated_decision=bool(s.meta.get("isolated_decision")),
            stop_reason=s.meta.get("stop_reason", ""),
            suppressed=s.meta.get("suppressed", 0),
            prefetch=bool(s.meta.get("prefetch")),
            available_count=len(s.meta.get("available_ids", [])),
        ))
    return dict(tools=tools, reflect=reflect)


def run(arm, question, search, config):
    h = Harness(Breakers())
    if arm=="A":
        pipeline = ResearchPipeline.with_native_provider(config,searcher=search)
        pipeline.client.harness = h
        calls = pipeline.client.usage_calls
    else:
        backend = Bailian(config)
        supervisor = Supervisor(search,backend,h)
        calls = backend.calls
    start = time.perf_counter()
    info = dict(arm=arm,question=question)
    try:
        r = pipeline.run(question,AgentState()) if arm=="A" else supervisor.run(question)
        info.update(status=r.trace.status, answer=r.answer, action=r.action, references=r.references,
                    citations=r.citations, stages=[(s.stage,s.status,round(s.duration_ms)) for s in r.trace.stages])
        if arm=="A":
            info["diagnostic"] = reflect_diagnostic(r.trace)
        if arm=="B":
            info["audits"]=[s.output["result"] for s in r.trace.stages if s.stage=="Reviewer"]
    except Exception as exc:
        info.update(status="error",error=type(exc).__name__)
    info.update(seconds=round(time.perf_counter()-start,3),usage=summarize_usage(calls))
    return info


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--paid",action="store_true",required=True)
    p.add_argument("--first",action="store_true")
    p.add_argument("--out",type=Path,default=ROOT)
    args=p.parse_args()
    base=Path.home()/"PaperAgent"
    load_local_env(base/".env")
    os.environ.update(SETTINGS)
    assert os.getenv("DASHSCOPE_API_KEY")
    config=dict(load_config(),model=BAILIAN,online_enabled=False,temperature=0,thinking=False,
                qwen_enable_thinking=False,evidence_harness=True)
    search=HybridSearcher(RetrievalConfig(cache_dir=base/".cache/models",corpus_dir=base/"corpus"))
    folder=args.out
    folder.mkdir(exist_ok=True,parents=True)
    files=[base/"corpus/chunks.jsonl",Path("eval/data/R.jsonl"),Path(__file__),Path("pipeline/research.py"),
           Path("pipeline/evidence_loop.py"),Path("pipeline/nli.py"),
           Path("pipeline/orchestrator.py"),Path("pipeline/stages.py"),Path("retrieval/hybrid_search.py")]
    manifest=dict(model=BAILIAN,settings=SETTINGS,temperature=0,thinking=False,cases=CASES,
                  sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    path=folder/"manifest.json"
    if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(manifest)):
        raise ValueError("Changed experiment: specify another --out")
    dump(path,manifest)
    search.search("language model",top_k=1)
    from pipeline.nli import score
    score("A model learns.","A model learns.")
    for i,(q,_,_) in enumerate(CASES,1):
        if args.first and i>1:
            break
        for arm in ("AB" if i%2 else "BA"):
            dest=folder/f"{i}{arm}.json"
            if dest.exists():
                row=json.loads(dest.read_text())
            else:
                print("start",dest.name,flush=True)
                row=run(arm,q+" 请分别说明两篇论文的方法或贡献，明确指出差异，并引用两篇论文。",search,config)
                dump(dest,row)
            u=row["usage"]
            print(dest.name,row["status"],row.get("error"),row["seconds"],u["total_tokens"],u["call_count"],flush=True)
            if row["status"]=="error" or not u["reported_calls"] or any(c.get("http_status") in (401,403,429) for c in u["calls"]):
                print([(c.get("error_type"),c.get("http_status")) for c in u["calls"]])
                raise SystemExit(1)


if __name__=="__main__":
    main()
