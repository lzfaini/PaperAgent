"""Summarize all trials, including failures. Manual support labels belong in review.json."""
from argparse import ArgumentParser
import json
from pathlib import Path
from html import escape


def stats(rows):
    usage=[r["usage"] for r in rows]
    if not all(u["call_count"]==u["reported_calls"] and u["total_tokens"] is not None for u in usage):
        raise ValueError("Token accounting incomplete")
    citations=sum(len(r["citations"]) for r in rows)
    checked=[v for r in rows for v in r["review"].values()]
    return dict(n=len(rows),answers=sum(r["answered"] for r in rows),
                tokens=sum(u["total_tokens"] for u in usage),
                input=sum(u["input_tokens"] for u in usage),
                output=sum(u["output_tokens"] for u in usage),
                calls=sum(u["call_count"] for u in usage),
                seconds=round(sum(r["seconds"] for r in rows),2),
                probes=sum(len(r["tools"]) for r in rows),
                cache_hits=sum(t.get("cache_hit",False) for r in rows for t in r["tools"]),
                suppressed=sum(t.get("suppressed",0) for r in rows for t in r["tools"]),
                gold_hits=sum(bool(set(r["citations"])&set(r["gold"])) for r in rows),
                citations=citations, checked=len(checked), supported=sum(v["supported"] for v in checked),
                precision=(sum(v["supported"] for v in checked)/citations if citations and len(checked)==citations else None))


def main():
    p=ArgumentParser()
    p.add_argument("directory",type=Path)
    d=p.parse_args().directory
    review=d/"review.json"
    labels=json.loads(review.read_text()) if review.exists() else {}
    rows={}
    for f in sorted(d.glob("R-*.json")):
        r=json.loads(f.read_text())
        r["answered"]=bool(r["citations"]) and r["action"]=="answer"
        r["review"]=labels.get(f.stem,{})
        assert set(r["review"])<=set(r["citations"])
        assert all(type(v["supported"]) is bool and v["reason"] for v in r["review"].values())
        rows.setdefault(r["id"],{})[r["version"]]=r
    assert rows and all(set(pair)=={"before","after"} for pair in rows.values())
    versions=["before","after"]
    groups={"all":list(rows),"paired_answers":[q for q,pair in rows.items() if all(r["answered"] for r in pair.values())]}
    result={k:{v:stats([rows[q][v] for q in ids]) for v in versions} for k,ids in groups.items() if ids}
    (d/"summary.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
    h="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>PaperAgent · Harness 对照</title><style>body{font:16px/1.6 system-ui;background:#f5f7fa;color:#203949;max-width:1100px;margin:3% auto;padding:0 3%}
    table{width:100%;border-collapse:collapse;white-space:nowrap}td,th{border-bottom:1px solid #ddd;padding:9px;text-align:right}th{background:#dfecef}div{overflow:auto}
    details,table{background:white}details{padding:12px;margin-bottom:12px}summary{cursor:pointer;color:#12655a}p{white-space:pre-wrap;overflow-wrap:anywhere}blockquote{font:15px/1.6 Georgia;border-left:3px solid #6aa;padding:8px}small{color:#596772}</style>
    <small>PAPERAGENT　/　QWEN3.7-PLUS　/　真实问答</small><h1>证据提前终止与去重 · 配对实验</h1>
    <p>before 为原检索循环，after 为预检索、去重与停查版本。两版统一使用 Qwen3.7-Plus 非思考模式、温度 0 和相同的格式校验。每题新会话，顺序交替，预热后串行运行。总耗时包含检索和模型调用，受服务负载影响。有效回答指给出完整回答且带引用。无引用不计入引用准确率，仍计入全量成本与原标注命中分母。由助手逐题逐个唯一引用段落核对原文，部分支持按未通过计。点击题目查看回答及原文。</p>"""
    for key,values in result.items():
        h+="<h2>"+("所有请求，包含失败" if key=="all" else "两版均有完整带引回答的题目")+"</h2><div><table><tr><th>版本</th><th>回答</th><th>模型调用</th><th>工具请求</th><th>总 Token</th><th>均耗时</th><th>原标注命中</th><th>引用支持</th></tr>"
        for v,a in values.items():
            support=f"{a['supported']}/{a['citations']}" if a["precision"] is not None else "—"
            h+=f"<tr><td>{v}</td><td>{a['answers']}/{a['n']}</td><td>{a['calls']}</td><td>{a['probes']}</td><td>{a['tokens']:,}</td><td>{a['seconds']/a['n']:.2f} s</td><td>{a['gold_hits']}/{a['n']}</td><td>{support}</td></tr>"
        h+="</table></div>"
    h+="<h2>逐题核对</h2>"
    for q,pair in rows.items():
        h+=f"<details><summary>{q}　{escape(pair['before']['question'])}</summary>"
        for v in versions:
            r=pair[v]
            h+=f"<h3>{v} · {r['usage']['total_tokens']:,} Token · {r['seconds']} s · {len(r['tools'])} 次工具请求</h3><p>{escape(r['answer'])}</p>"
            for cid in r['citations']:
                label=r['review'].get(cid)
                note=(("支持" if label["supported"] else "不支持")+" · "+label["reason"]) if label else "未复核"
                h+=f"<small>{escape(cid)}　{escape(note)}</small><blockquote>{escape(r['cited_text'][cid])}</blockquote>"
        h+="</details>"
    (d/"report.html").write_text(h+"</html>",encoding="utf-8")


if __name__=="__main__":
    main()
