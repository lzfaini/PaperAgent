"""Paired validation results; V3 controls use its frozen predictions, not historical timers."""
import json
import math
import statistics as st
from collections import Counter
from eval.scoped_select import ROOT, Path
from eval.v3_report import variance


def main():
    rows=[json.loads(p.read_text(encoding="utf8")) for p in sorted((ROOT/"paired").glob("R-*.json"))]
    expected={r["id"] for r in json.loads(Path("benchmarks/advanced/runs.json").read_text(encoding="utf8"))
              if r["split"]=="validation"}
    assert {r["id"] for r in rows}==expected and len(rows)==50
    changes=[]
    for r in rows:
        v3=json.loads((Path("benchmarks/rerank-v3/paired")/(r["id"]+".json")).read_text())
        assert v3["gold"]==r["gold"] and len(r["gold"])==1
        r["V3"]=v3["B"]
        g=r["gold"][0]
        old,new=g in r["V3"]["ids"][:5],g in r["B"]["ids"][:5]
        if old!=new:
            changes.append(f"- {r['id']} · {'新增' if new else '丢失'} · {r['query']}")
    data={}
    lines=["# V4 · 验证集重排评测","",
           "沿用按论文划分的 50 道验证题。V3 错例已用于设计 V4，该集合属于回归集，不能视作新盲测。"
           "只用开发集 50 题回放 108 个组合，在打分量不超过原来 60% 的条件下依次优先命中数、NDCG 和较小候选池。"
           "仅根据问题与语料目录匹配论文，不用标准答案选择候选。若只识别到一个论文且候选足够，"
           "取同论文前 20 条，原始排名权重 35%。其余沿用 V3。","",
           "A、V4 使用同一批冻结召回候选、相同英文译文与 BGE-reranker-base，在 CPU 预热后按题交替执行。"
           "计时覆盖重排阶段，不含索引加载、首次检索和回答生成。V3 只复用旧排名做质量对照。","",
           "|策略|命中|Recall@5|MRR@5|NDCG@5|打分对|平均 ms|P95 ms|","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,label in [("A","完整重排"),("V3","V3 历史"),("B","V4")]:
        ranks=[next((i for i,c in enumerate(r[k]["ids"][:5],1) if c in r["gold"]),math.inf) for r in rows]
        d=data[k]=dict(hits=sum(x<=5 for x in ranks),mrr=st.mean(1/x for x in ranks),
                       ndcg=st.mean(1/math.log2(x+1) for x in ranks),pairs=sum(r[k]["pairs"] for r in rows))
        tail="—|—"
        if k!="V3":
            times=sorted(r[k]["ms"] for r in rows)
            d.update(mean_ms=st.mean(times),p95=times[47])
            tail=f"{d['mean_ms']:.1f}|{d['p95']:.1f}"
        lines.append(f"|{label}|{d['hits']}/50|{d['hits']/50:.0%}|{d['mrr']:.4f}|{d['ndcg']:.4f}|{d['pairs']}|{tail}|")
    data["modes"]=Counter(r["B"]["mode"] for r in rows)
    data["saving"]=1-data["B"]["mean_ms"]/data["A"]["mean_ms"]
    data["ci"]=variance(rows)
    lines+=["",f"相对完整重排平均耗时降低 {data['saving']:.2%}。按论文配对重采样 2000 次的 95% 区间为 "
            f"{data['ci'][0]:.1%} 至 {data['ci'][1]:.1%}。按题计分的单次实验不代表线上时延保证。",
            "",f"单篇路径触发 {data['modes']['scoped']} 次。仅点名一篇但实际需要其他文献时，限定论文可能漏召回。"
            "语料较小且问题经常明确给出论文名，泛化能力需要新题验证。","","## 相对 V3 的命中变化","",*changes,
            "","## 复现","","项目根目录执行 python -m eval.scoped_select。WSL 执行 bash scripts/antigravity.sh eval-scoped，"
            "已有配对会复用。再执行 python -m eval.scoped_report。需要重新计时时，先另存 paired 目录。"]
    (ROOT/"summary.json").write_text(json.dumps(data,indent=2),encoding="utf8")
    (ROOT/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
