"""Secondary local ablation: change only the question shown to each reader."""
import json
import time
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from eval.multi_ablation import fixtures,ROOT,PAIRS,TASK,timed
from pipeline.research import Supervisor,ollama,schema,TEXT,MODEL
from pipeline import nli
from retrieval.child_dense import local


def main():
    chunks,_=fixtures()
    dst=ROOT.parent/"scoped"
    dst.mkdir(exist_ok=True)
    meta=json.loads((ROOT/"manifest.json").read_text())
    assert meta["digest"]==next(m["digest"] for m in local("tags")["models"] if m["name"]==MODEL)
    nli.score("A model learns.","A model learns.")
    ollama("Warmup","输出OK",{},schema(text=TEXT))
    for i in range(1,len(PAIRS)+1):
        path=dst/f"{i:02}.json"
        if path.exists():
            continue
        before=json.loads((ROOT/path.name).read_text())
        cards=before["cards"]
        sup=Supervisor(SimpleNamespace(chunks=chunks),model=ollama)
        sup.calls=[]
        def reader(c):
            single=Supervisor(sup.searcher,model=ollama)
            single.calls=sup.calls
            single.question="请仅概述 "+c["pid"]+" 的核心贡献或方法，不负责跨论文比较。"
            doc=dict(chunks[c["cid"]],text=c["quote"])
            return single.read(c["pid"],[doc],single.question)
        def parallel():
            with ThreadPoolExecutor(max_workers=2) as pool:
                return list(pool.map(reader,cards))
        row=dict(question=before["question"],cards=cards,parallel=timed(parallel,sup))
        notes=row["parallel"]["result"]
        def draft():
            if not all(notes):
                return ""
            data=dict(question=row["question"],evidence=cards,notes=[d["finding"] for d in notes])
            return sup.model("Comparison",TASK,data,schema(text=TEXT))["text"]
        row["multi"]=timed(draft,sup)
        claims=[(row["multi"]["result"],[0,1])]
        row["review"]=timed(lambda:sup.review(claims,cards),sup)
        path.write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding="utf8")
        print(i,bool(row["multi"]["result"]),flush=True)


if __name__=="__main__":
    main()
