"""Render offline metrics and paired wins/losses from complete candidate logs."""
import json
from collections import Counter
from eval.advanced_prepare import ROOT


def main():
    rows=json.loads((ROOT/"runs.json").read_text(encoding="utf8"))
    summary=json.loads((ROOT/"summary.json").read_text())
    assert len(rows)==100 and all("mrr5" in r["runs"]["hybrid"] for r in rows)
    lines=["# Advanced RAG · 100 题检索消融实验","",
           "本次衡量检索层。固定原始问题和已有英文译文，以原始 chunk ID 精确匹配。"
           "所有策略均在 Cross-Encoder 重排序前计分，不与历史重排序后结果直接比较。"
           "两组各 50 题，沿用按论文划分的开发集与验证集。","",
           "## 实现范围","",
           "- hybrid 使用 BGE-M3 中文原问与 BM25 英文译文各召回 20 条，RRF k=5。",
           "- parent 在基线上叠加 400 字符子块 BM25，步长 300。同一父块取最高分，返回原文与原 ID。1,759 个父块产生 5,129 个子块。",
           "- multi 增加英文问题向量检索，与中文语义检索互补。复用原有译文，没有为此单独调用生成模型。",
           "- hyde 用本机 Ollama qwen3.5:4b 针对原问题生成假设性英文段落，仅用于向量召回。假设不进入证据。",
           "- all 一次融合原始混合列表及三条新增通道，route 依次按数值、贡献、机制与比较、其他选择其中一条增量通道或基线。",
           "- 路由分布为 "+str(dict(Counter(r["route"] for r in rows)))+"。","",
           "MRR 在系统返回的候选列表内计算，最多 40 条，未找到记 0。MRR@5 只计前五。耗时为各通道实测后相加的串行估计，"
           "共用部分只测一次，包含本轮生成假设的开销，不含已有翻译、模型和索引预加载、后续重排与生成答案。单位为毫秒。",""]
    for part,title in [("all","全部"),("development","开发集"),("validation","验证集")]:
        block=[r for r in rows if part=="all" or r["split"]==part]
        lines.extend(["## "+title,"","|策略|Recall@5|MRR|MRR@5|NDCG@5|检索|生成|合计|较基线新增命中 / 丢失|",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for name,s in summary[part].items():
            diff=[r["runs"][name]["recall"]-r["runs"]["hybrid"]["recall"] for r in block]
            lines.append(f"|{name}|{s['recall']:.1%}|{s['mrr']:.4f}|{s['mrr5']:.4f}|{s['ndcg']:.4f}|"
                         f"{s['lookup_ms']:.1f}|{s['gen_ms']:.1f}|{s['total_ms']:.1f}|"
                         f"{sum(d>0 for d in diff)} / {sum(d<0 for d in diff)}|")
        lines.append("")
    lines += ["## 决策与复现","","全通道在验证集上的 Recall@5 与基线相同。保留 Run.cmd 的默认策略。"
              "Run-Advanced.cmd 用于在 Windows 本机切换到规则路由，使用同一个 8012 端口，启动前请先停止旧实例。"
              "需要 Ollama 本机模型，HyDE 连接失败时回退到其他可用通道。常规网页仍走原有重排。",
              "","在项目根目录运行下列命令。已有假设段落会复用，重跑会刷新排名与计时。","",
              "~~~powershell","python -m eval.advanced_prepare",
              "wsl.exe -d Ubuntu-24.04 -u paperagent -- bash scripts/antigravity.sh advanced",
              "python -m eval.advanced_report","~~~","","## 路由漏召回复盘",""]
    for r in rows:
        if r["runs"]["hybrid"]["recall"]>r["runs"]["route"]["recall"]:
            lines.append(f"- {r['id']} · {r['route']} · {r['query']}")
    (ROOT/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
