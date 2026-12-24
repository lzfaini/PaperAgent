"""Paid replay of the original single-agent path with restricted diagnostic output."""
import re
from eval.research_ab import (argparse, json, os, time, Path, AgentState, ResearchPipeline, Harness,
                              Breakers, load_config, load_local_env, BAILIAN, SETTINGS,
                              HybridSearcher, RetrievalConfig, dump, summarize_usage)
from providers import AssistantTurn

ROOT = Path("benchmarks/multi-v3")


def setup():
    home=Path.home()/"PaperAgent"
    load_local_env(home/".env")
    os.environ.update(SETTINGS)
    assert os.getenv("DASHSCOPE_API_KEY")
    config=dict(load_config(),model=BAILIAN,online_enabled=False,temperature=0,thinking=False,
                qwen_enable_thinking=False,evidence_harness=True)
    search=HybridSearcher(RetrievalConfig(cache_dir=home/".cache/models",corpus_dir=home/"corpus"))
    return config,search


def single(question,search,config):
    pipe=ResearchPipeline.with_native_provider(config,searcher=search)
    pipe.client.harness=Harness(Breakers())
    original=pipe.client.metered_stream
    events=[]
    def capture(stage,**req):
        for event in original(stage,**req):
            if stage=="Evidence" and isinstance(event,AssistantTurn):
                events.append(dict(tools=[t["name"] for t in event.tool_calls],final=not req["tool_schemas"]))
            yield event
    pipe.client.metered_stream=capture
    start=time.perf_counter()
    result=pipe.run(question,AgentState())
    diagnostic=[]
    for s in result.trace.stages:
        if s.stage=="Reflect":
            diagnostic.append(dict(stage=s.stage,status=s.status,decision=s.output,meta=s.meta))
        if s.stage=="EvidenceTool":
            diagnostic.append(dict(stage=s.stage,status=s.status,tool=s.meta.get("tool"),
                                   ids=[d["chunk_id"] for d in s.output]))
    return dict(question=question,seconds=round(time.perf_counter()-start,3),events=events,
                diagnostic=diagnostic,answer=result.answer,status=result.trace.status,
                references=result.references,usage=summarize_usage(pipe.client.usage_calls))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--paid",action="store_true",required=True)
    p.add_argument("--name",choices=["probe","repair","check","rerun"],required=True)
    args=p.parse_args()
    ROOT.mkdir(exist_ok=True,parents=True)
    config,search=setup()
    if args.name=="check":
        from pipeline.client import NativeProviderClient
        try:
            client=NativeProviderClient(dict(config,_retry_timeout=15))
            client.complete("Health","Return OK.")
            print("available")
        except Exception as exc:
            code=str(getattr(exc,"code",""))
            print(type(exc).__name__,getattr(exc,"status_code",None),
                  code if re.fullmatch("[a-zA-Z0-9._-]{1,64}",code) else "unknown")
        return
    for i in range(1,2 if args.name=="probe" else 5):
        path=ROOT/f"{args.name}-{i}.json"
        if path.exists():
            continue
        q=json.loads(Path(f"benchmarks/research-v2/{i}A.json").read_text())["question"]
        row=single(q,search,config)
        dump(path,row)
        print(path,row["status"],row["seconds"],row["usage"]["total_tokens"],flush=True)
        if row["usage"]["failed_calls"]:
            break


if __name__=="__main__":
    main()
