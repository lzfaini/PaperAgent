import json
import time
from pathlib import Path
from retrieval.hypothesis import generate

ROOT=Path("benchmarks/advanced")


def main():
    folder=ROOT/"hyde"
    folder.mkdir(parents=True,exist_ok=True)
    for i,line in enumerate(Path("eval/data/R.jsonl").read_text(encoding="utf8").splitlines()):
        row=json.loads(line)
        dest=folder/(row["id"]+".json")
        if dest.exists():
            assert json.loads(dest.read_text(encoding="utf8"))["query"]==row["query"]
            continue
        start=time.perf_counter()
        text=generate(row["query"],120)
        item=dict(query=row["query"],text=text,ms=(time.perf_counter()-start)*1000)
        dest.write_text(json.dumps(item,ensure_ascii=False),encoding="utf8")
        if i%10==0:
            print(i+1,flush=True)


if __name__=="__main__":
    main()
