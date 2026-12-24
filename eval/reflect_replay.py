"""Replay the recorded evidence path. Only the isolated decision uses live local inference."""
from types import SimpleNamespace
from unittest.mock import patch
import json
from pathlib import Path
from pipeline.orchestrator import ResearchPipeline
from pipeline.trace import TurnTrace
from pipeline.resilience import Harness, Breakers
from pipeline.research import MODEL
from providers import AssistantTurn

ROOT=Path("benchmarks/multi-v3")


def replay(record, chunks, decide, enabled=True):
    steps=[s for s in record["diagnostic"] if s["stage"]=="EvidenceTool"]
    assert [s["tool"] for s in steps]==["search_papers"]*2+["retrieve_chunk"]*2
    rows=[[chunks[k] for k in s["ids"]] for s in steps]
    state={"position":0,"final":0}

    def fetch(*args,**kwargs):
        index=state["position"]
        state["position"]+=1
        return rows[index]

    def stream(**kw):
        i=state["position"]
        if i==4:
            state["final"]+=1
            assert kw["tool_schemas"]==[]
            if len(kw["messages"])==1:
                yield decide(kw)
                return
        name=record["events"][i]["tools"][0]
        args={"query":f"paper {i}"} if i<2 else {"chunk_id":rows[min(i,3)][1]["chunk_id"],"context":1}
        yield AssistantTurn("",[dict(id=f"t{i}",name=name,input=args)],0,0)

    searcher=SimpleNamespace(config=SimpleNamespace(result_top_k=5),search=fetch,passages=fetch,chunks=chunks)
    pipe=ResearchPipeline.with_native_provider(dict(model=MODEL,evidence_harness=enabled),searcher=searcher)
    pipe.client.harness=Harness(Breakers())
    trace=TurnTrace(0,record["question"])
    nlu=dict(standalone_query=record["question"],intent="new_search",comparison_targets=["Self-RAG","Toolformer"])
    with patch("pipeline.client.stream",stream):
        result=pipe.evidence_loop.run(nlu,{},[],trace,lambda *a,**kw:None)
    return dict(state=state,decision=result.reflection,meta=trace.stages[-1].meta,
                selected=[d["paper_id"] for d in result.evidence],calls=pipe.client.usage_calls)


def fixture():
    record=json.loads((ROOT/"probe-1.json").read_text(encoding="utf8"))
    chunks={r["chunk_id"]:r for r in map(json.loads,Path("corpus/chunks.jsonl").read_text(encoding="utf8").splitlines())}
    return record,chunks


def main():
    from retrieval.child_dense import local
    def live(kw):
        response=local("chat",dict(model=MODEL,stream=False,think=False,format="json",
            options=dict(temperature=0,num_ctx=8192,num_predict=500),
            messages=[dict(role="system",content=kw["system"]),*kw["messages"]]))
        return AssistantTurn(response["message"]["content"],[],response["prompt_eval_count"],response["eval_count"])
    probe,chunks=fixture()
    result=replay(probe,chunks,live)
    (ROOT/"local-decision.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    print(result["state"],result["decision"]["action"],result["selected"])


if __name__=="__main__":
    main()
