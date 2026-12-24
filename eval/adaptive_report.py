"""Aggregate the frozen R100 checkpoint files without further inference."""
import json
from pathlib import Path
from statistics import mean
from collections import Counter

ROOT=Path("benchmarks/adaptive")


def summarize(rows):
    result={}
    for name in rows[0]["ranks"]:
        values=[r["metrics"][name] for r in rows]
        reciprocal=[next((1/i for i,c in enumerate(r["ranks"][name],1) if c in r["gold"]),0)
                    for r in rows]
        result[name]=dict(recall=mean(m["recall"] for m in values),mrr=mean(reciprocal),
                          mrr5=mean(m["mrr"] for m in values),ndcg=mean(m["ndcg"] for m in values))
    return result


def main():
    rows=[json.loads(p.read_text(encoding="utf8")) for p in sorted((ROOT/"runs").glob("R-*.json"))]
    assert len(rows)==len({r["id"] for r in rows})==100
    gates=Counter(r["stats"]["level"] for r in rows)
    assert not any(r["stats"]["errors"] for r in rows)
    timings={key:mean(r[key] for r in rows) for key in ("base_ms","adaptive_ms","baseline_history_ms","adaptive_ce_ms")}
    groups={"all":rows}
    for name in ("development","validation","high","medium","low"):
        groups[name]=[r for r in rows if name in (r["split"],r["stats"]["level"])]
    summary={name:summarize(group) for name,group in groups.items() if group}
    diff={r["id"]:r["metrics"]["adaptive_ce"]["recall"]-r["metrics"]["baseline_ce"]["recall"] for r in rows}
    results=dict(counts=gates,timings=timings,quality=summary,delta=diff)
    (ROOT/"summary.json").write_text(json.dumps(results,indent=2),encoding="utf8")
    lines=["# Advanced RAG V2 · 自适应检索","",
           "100 个中英配对问题，开发和验证按论文划分，各 50 题。标准片段 ID 精确匹配。候选池 MRR 在列表之外记 0，比较不同池大小时优先看 MRR@5。",
           "",f"按两路前五名的一致性路由。首位相同或重合至少 3 条为高，命中 {gates['high']} 题，保留原排序。"
           f"其余有交集为中，命中 {gates['medium']} 题。无交集为低，命中 {gates['low']} 题，仅这些问题生成 HyDE。",
           "","原混合列表权重 1，RRF k=5。中档子块和英文多查询权重 0.4、0.3。低档子块、多查询、HyDE 权重 0.55、0.4、0.5。"
           "子块查询及假设生成与 CPU 召回重叠执行。假设只作为检索输入。","",
           "base 是原始混合召回，adaptive 为自适应召回。baseline_ce 使用原最多 40 条候选，base12_ce 是相同预算对照。"
           "adaptive_ce 及预算对照在中低档最多重排 12 条，高档沿用原池。重排模型 BGE-reranker-base，原排序与模型名次等权。",
           "","## 平均耗时","",
           f"本轮直接测得基础召回 {timings['base_ms']:.1f} ms，自适应召回 {timings['adaptive_ms']:.1f} ms，含在线本地 HyDE。"
           f"历史完整基线 {timings['baseline_history_ms']:.1f} ms，V2 含重排混合估算 {timings['adaptive_ce_ms']:.1f} ms。",
           "历史基线逐题复核问题、英文译文、标签及全部候选顺序后复用。高档完全复用历史结果和耗时，中低档 V2 重新实测。"
           "预算对照由历史纯模型排序截取重算。不同批次运行耗时仅供参考，未实测同机同批加速比。",""]
    for name,table in summary.items():
        lines.extend([f"## {name} · {len(groups[name])} 题","","|方案|Recall@5|MRR|MRR@5|NDCG@5|","|---|---:|---:|---:|---:|"])
        for mode,s in table.items():
            lines.append(f"|{mode}|{s['recall']:.1%}|{s['mrr']:.4f}|{s['mrr5']:.4f}|{s['ndcg']:.4f}|")
        lines.append("")
    lines+=["## 重排后命中变化",""]
    for r in rows:
        delta=diff[r["id"]]
        if delta:
            lines.append(f"- {r['id']} {'新增' if delta>0 else '丢失'} · {r['stats']['level']} · {r['query']}")
    lines+=["","## 运行","", "Run-Adaptive.cmd 用于试用，Run.cmd 保持原有策略。两者使用同一端口。"
            "在 Windows 项目目录运行 python -m retrieval.child_dense 构建本地索引。"
            "在 WSL 中执行 bash scripts/antigravity.sh eval-adaptive 可断点续跑，依赖本机历史 bilingual/full 基线记录。"
            "执行 python -m eval.adaptive_report 汇总。参数变更时应先另存旧 runs 目录，避免混合实验。"]
    (ROOT/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
