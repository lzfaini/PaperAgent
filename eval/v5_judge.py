"""Offline Ollama yes/no auditor; no gold labels or category in prompt."""
import hashlib
import json
import time
import urllib.request
from eval.v5_cases import ROOT, cases
from pipeline.atomic import split
from pipeline.citations import CITATION_PATTERN

MODEL = "qwen3.5:4b"
SYSTEM = ("判断英文证据是否完整支持中文陈述。所有事实、数值、范围、方向必须有依据。"
          "只要部分无依据、夸大或矛盾就输出N。完全支持输出Y。只输出一个字母。")


def query(evidence, text):
    return dict(model=MODEL, stream=False, think=False,
                options=dict(temperature=0, seed=42, num_ctx=2048, num_predict=5),
                messages=[dict(role="system",content=SYSTEM),dict(role="user",content=json.dumps(
                    dict(evidence=evidence, claim=text),ensure_ascii=False))])


def key(body):
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def units(answer, granular):
    parts = split([answer]) if granular else [{"text":answer}]
    return [CITATION_PATTERN.sub("",p["text"]).strip().rstrip("。").strip() for p in parts]


def main():
    cache = ROOT/"judge"
    cache.mkdir(parents=True,exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for i,row in enumerate(cases()):
        if "/absent]" in row["answer"]:
            continue
        for text in dict.fromkeys(units(row["answer"],False)+units(row["answer"],True)):
            body = query(row["evidence"]["text"], text)
            dest = cache/(key(body)+".json")
            if dest.exists():
                continue
            start = time.perf_counter()
            with opener.open("http://127.0.0.1:11434/api/chat",json.dumps(body).encode(),timeout=120) as res:
                data = json.load(res)
            verdict = data["message"]["content"].strip().upper()
            if verdict not in {"Y","N"}:
                raise ValueError(f"Invalid verdict {verdict!r}")
            record = dict(model=data["model"], supported=verdict=="Y", ms=(time.perf_counter()-start)*1000,
                          tokens=data["prompt_eval_count"]+data["eval_count"])
            dest.write_text(json.dumps(record),encoding="utf8")
        if i%10==0:
            print(i+1,flush=True)


if __name__=="__main__":
    main()
