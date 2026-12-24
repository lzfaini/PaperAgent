"""Make a standalone, offline R100 report from two complete local runs."""
import html
import json
from pathlib import Path
from collections import Counter
from statistics import median
from argparse import ArgumentParser


def read(path):
    return json.loads(path.read_text())


def rank(item,method):
    return next((n for n,c in enumerate(item["ranks"][method],1) if c in item["gold"]),999)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=Path("eval/results/bilingual"))
    p.add_argument("--html",type=Path,default=Path("eval/results/phase1.html"))
    args=p.parse_args()
    full=args.base/"full"
    sparse=args.base/"sparse"
    report=read(full/"report.json")
    chosen=report["selected"]
    labels={"bm25":"BM25 原文","bm25_en":"BM25 英译","dense":"BGE-M3","hybrid":"RRF 混合",
            "blend-0.5":"默认重排","candidate":f"开发集选定 · 初排权重 {chosen[6:]}"}
    rows=[]
    for path in sorted(full.glob("R-*.json")):
        item=read(path)
        base=read(sparse/path.name)
        assert all(base[k]==item[k] for k in ("query","lexical","gold","split"))
        item["ranks"].update(base["ranks"])
        positions=[rank(item,k if k!="candidate" else chosen) for k in labels]
        a,b=positions[-2:]
        change="新增" if b<=5<a else "退化" if a<=5<b else "仍未命中" if b>5 else "均命中"
        rows.append((item,positions,change))
    assert len(rows)==100
    markup="""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PaperAgent · R100 离线实验</title>
<style>
body{font:16px/1.65 system-ui;background:#f5f7f9;color:#173447;margin:4% auto;padding:0 3%;max-width:1180px}
h1,h2{letter-spacing:-.02em}h1{margin:.3em 0}small,summary{color:#476274}b,.hit{color:#006756}
table{width:100%;background:white;border-collapse:collapse;margin:12px 0;font-size:14px}
td,th{padding:9px;border-bottom:1px solid #dae4ea;text-align:left}th{background:#e5eef3}td{font-variant-numeric:tabular-nums}
div{overflow:auto}details{min-width:260px}summary{cursor:pointer}select,input{padding:9px;border-radius:6px;border:1px solid #abc}
.red{color:#b5492c}code{overflow-wrap:anywhere}
</style><main><small>PAPERAGENT　/　R100　/　离线评测</small>
<h1>论文检索 · 证据排名对比</h1>
<p>20 篇论文，按论文分为开发集和验证集，每组 50 题。语义检索使用原问题，关键词检索和重排使用预先固定的英文译文。未调用付费裁判。</p>
<p>每题按仓库原始证据 ID 计分，未命中不等同于回答错误。线上改写由模型动态生成，效果需另测。所有超参数仅按开发集选择。</p>"""
    for group,title in (("validation","验证集"),("development","开发集")):
        sub=[r for r in rows if r[0]["split"]==group]
        counts=Counter(r[2] for r in sub)
        data=report[group]
        markup+=f'<h2>{title}</h2><b>相对默认重排，新增 {counts["新增"]} 题，退化 {counts["退化"]} 题</b>'
        markup+=f'　检索 P50 {data["p50_ms"]:.0f} ms · P95 {data["p95_ms"]:.0f} ms'
        markup+="<table><tr><th>方法</th><th>Hit@5</th><th>Recall@5</th><th>nDCG@5</th></tr>"
        metrics={**read(sparse/"report.json")[group]["metrics"],**data["metrics"]}
        for k,title in labels.items():
            m=metrics[chosen if k=="candidate" else k]
            markup+=f'<tr><td>{title}</td><td>{m["hit5"]:.1%}</td><td>{m["recall5"]:.1%}</td><td>{m["ndcg5"]:.4f}</td></tr>'
        markup+="</table>"
    markup+="""<h2>逐题复盘</h2><p>数字为首个标注段落的排名，绿色表示进入前五，— 表示未进入候选。点问题查看译文、证据 ID 与候选列表。</p>
<select id="s"><option value="validation">验证集</option><option value="development">开发集</option></select>
<select id="m"><option value="">全部</option><option>退化</option><option>新增</option><option>仍未命中</option><option>均命中</option></select>
<input id="q" placeholder="按题号、论文名搜索"><div><table><thead><tr><th>题号</th><th>问题</th><th>结果</th><th>原文</th><th>英译</th><th>向量</th><th>混合</th><th>默认</th><th>选定</th></tr></thead><tbody>"""
    for item,pos,change in rows:
        desc=html.escape(item["lexical"])+"<br>标注 "+html.escape(", ".join(item["gold"]))
        for method in ("blend-0.5",chosen):
            desc+="<br>"+method+" 前五<br>"+html.escape(" · ".join(item["ranks"][method][:5]))
        markup+=f'<tr data-s="{item["split"]}" data-m="{change}"><td>{item["id"]}</td><td><details><summary>{html.escape(item["query"])}</summary><code>{desc}</code></details></td><td class="{"red" if change=="退化" else ""}">{change}</td>'
        for v in pos:
            markup+=f'<td class="{"hit" if v<=5 else ""}">{v if v!=999 else "—"}</td>'
        markup+="</tr>"
    markup+="""</tbody></table></div><script>
const s=document.querySelector('#s'),m=document.querySelector('#m'),q=document.querySelector('#q');
function filter(){document.querySelectorAll('tr[data-s]').forEach(r=>r.hidden=r.dataset.s!==s.value||(m.value&&m.value!==r.dataset.m)||!r.textContent.toLowerCase().includes(q.value.toLowerCase()))}
s.onchange=m.onchange=q.oninput=filter;filter();
</script></main></html>"""
    args.html.write_text(markup,encoding="utf-8")
    print(args.html)


if __name__=="__main__":
    main()
