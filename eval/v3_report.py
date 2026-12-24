"""Measured paired inference and post-hoc rank fusion controls, no further model calls."""
import json
import math
import random
import statistics as st
from pathlib import Path
from eval.v3_select import ROOT


def metrics(ids,gold):
    rank=ids.index(gold)+1 if gold in ids else math.inf
    return (int(rank<=5),1/rank,1/math.log2(rank+1) if rank<=5 else 0)


def variance(rows):
    rng=random.Random(638)
    buckets={}
    for r in rows:
        buckets.setdefault(r["gold"][0].split(":")[0],[]).append(r)
    savings=[]
    for _ in range(2000):
        sample=[r for group in rng.choices(list(buckets.values()),k=len(buckets)) for r in group]
        savings.append(1-sum(r["B"]["ms"] for r in sample)/sum(r["A"]["ms"] for r in sample))
    return sorted(savings)[49],sorted(savings)[1949]


def main():
    rows=[json.loads(f.read_text()) for f in sorted((ROOT/"paired").glob("R-*.json"))]
    assert len({r["id"] for r in rows})==len(rows)==100
    selected=json.loads((ROOT/"selection.json").read_text())["selected"]
    for r in rows:
        assert len(r["gold"])==1 and r["policy"]==selected
        base=json.loads(Path("benchmarks/adaptive/runs",r["id"]+".json").read_text(encoding="utf8"))
        for arm,weight,control in [("A",0.25,"weight"),("B",0.5,"cut")]:
            scored=r[arm]["scores"]
            orig=base["ranks"]["base"][:len(scored)]
            assert set(orig)==set(scored) and r[arm]["pairs"]==len(scored)
            order=sorted(scored,key=lambda c:(-scored[c],c))
            def blend(cid):
                return (1-weight)/(6+order.index(cid))+weight/(6+orig.index(cid))
            r[control]=dict(ids=sorted(orig,key=lambda cid:(-blend(cid),cid)))
    labels=dict(A="原池 0.50",cut="仅缩池 0.50",weight="原池 0.25",B="缩池 0.25")
    lines=["# 重排序预算实验 · PaperAgent R100","",
           "A、B 使用同一批冻结的混合召回候选、英文译文与 BGE-reranker-base，预热后按题交替 AB/BA。"
           "每题两次独立推理，测量重排调用，不计模型加载、前置召回、问答生成或联网耗时。"
           "两个单变量对照只用同批实际分数重算名次，不另计时。","",
           "按论文划分 50 题开发、50 题验证。仅用开发集历史排名枚举 240 个单调预算与融合权重组合，"
           "要求至少节省 30% 的打分对，依次优选命中数、NDCG@5、少打分。"
           "首名相同或前五交集至少 3 个时取前 8 个，否则取前 28 个。原排名权重 25%，模型排名 75%。"
           "原池最多 40 条，按去重后的实际数量统计。MRR 按本组候选列表计算，未召回记零。",""]
    output={}
    for split in ("all","development","validation"):
        sub=[r for r in rows if split=="all" or r["split"]==split]
        assert len(sub)==(100 if split=="all" else 50)
        data={}
        lines += [f"## {split} · {len(sub)} 题","","|策略|命中|Recall@5|MRR|NDCG@5|打分对|均值 ms|P95 ms|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for arm,label in labels.items():
            hits,rr,ndcg=zip(*(metrics(r[arm]["ids"],r["gold"][0]) for r in sub))
            d=data[arm]=dict(hits=sum(hits),recall=st.mean(hits),mrr=st.mean(rr),ndcg=st.mean(ndcg))
            tail="—|—|—"
            if arm in ("A","B"):
                times=sorted(r[arm]["ms"] for r in sub)
                d.update(pairs=sum(r[arm]["pairs"] for r in sub),mean_ms=st.mean(times),p95_ms=times[math.ceil(.95*len(times))-1])
                tail=f"{d['pairs']}|{d['mean_ms']:.1f}|{d['p95_ms']:.1f}"
            lines.append(f"|{label}|{sum(hits)}|{d['recall']:.1%}|{d['mrr']:.4f}|{d['ndcg']:.4f}|{tail}|")
        data["time_saving"]=1-data["B"]["mean_ms"]/data["A"]["mean_ms"]
        data["pair_saving"]=1-data["B"]["pairs"]/data["A"]["pairs"]
        lo,hi=variance(sub)
        data["time_interval"]=[lo,hi]
        output[split]=data
        lines += ["",f"打分量减少 {data['pair_saving']:.2%}，平均耗时减少 {data['time_saving']:.2%}。"
                  f"按论文整组配对重采样 2,000 次的耗时降幅 95% 区间为 {lo:.1%} 至 {hi:.1%}。",""]
    lines+=["## 命中变动","","验证集曾用于前序版本评测，不能视为全新盲测。总命中持平不能证明质量等效。",""]
    for r in rows:
        a,b=[r["gold"][0] in r[k]["ids"][:5] for k in "AB"]
        if a!=b:
            lines.append(f"- {r['id']} · {r['split']} · {r['level']} · {'新增' if b else '丢失'}")
    lines+=["","## 复现","","在项目根目录执行 python -m eval.v3_select 重新回放开发集。"
            "WSL 中 bash scripts/antigravity.sh eval-budget 执行配对实测，已有记录会复用。"
            "重新计时前先另存 paired 目录。python -m eval.v3_report 重新生成报告。"
            "Run-Budget.cmd 启动试用版，Run.cmd 仍使用原策略。"]
    (ROOT/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    (ROOT/"summary.json").write_text(json.dumps(output,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
