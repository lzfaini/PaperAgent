"""Real local NLI on a compound answer; generation and judge are fixed fixtures."""
import json
import os
from pathlib import Path
from pipeline.stages import GenerateStage


def main():
    os.environ.update(PAPERAGENT_TRUSTED_RAG="1", PAPERAGENT_ATOMIC="1", PAPERAGENT_NLI="guard")
    texts = ["Accuracy increased from 70% to 80%.", "The model does not retrieve any external documents."]
    evidence = [dict(paper_id="p",chunk_id=str(i),text=t) for i,t in enumerate(texts)]
    calls = []
    class Fixture:
        def complete(self, stage, prompt):
            calls.append(stage)
            if stage == "Generate":
                if len(calls) == 1:
                    return "准确率从70%提升至80% [p/0]；该模型会检索外部文档 [p/1]。"
                return "准确率从70%提升至80% [p/0]。该模型不检索外部文档 [p/1]。"
            return json.dumps(dict(action="answer", claims=[
                dict(id=i+1, kind="paper", supported=True, quotes=[dict(citation=f"[p/{i}]",quote=t)])
                for i,t in enumerate(texts)]))
    output = GenerateStage(Fixture()).run("实验表现？", dict(intent="new_search",standalone_query="实验表现？"),
        dict(action="answer",sufficient=True),evidence)
    audit = output["grounding_validation"]
    report = dict(fixture="mock generator and judge, real local NLI", calls=calls, audit=audit, answer=output["answer"])
    Path("benchmarks/atomic-probe.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    print(calls, audit.get("initial_nli"), audit.get("nli"), output["answer"])
    assert audit["initial_nli"]["blocked"] == 1 and audit["valid"] and audit["nli"]["checked"] == 2


if __name__ == "__main__":
    main()
