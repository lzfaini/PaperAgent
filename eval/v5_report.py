"""Cumulative verifier ablation. Frozen candidates, one preselected excerpt per answer."""
import json
import os
from collections import Counter
from eval.v5_cases import ROOT, cases
from eval.v5_judge import key, query, units
from pipeline import trusted, nli
from pipeline.stages import validate_citations


def evaluate(row, group):
    evidence, answer = row["evidence"], row["answer"]
    ok = validate_citations(answer,[evidence])["valid"]
    doc, chunk, quote = (evidence[k] for k in ("paper_id","chunk_id","text"))
    token = f"[{doc}/{chunk}]"
    records = []
    for text in units(answer,group in "EF"):
        rec = dict(text=text, keep=ok, tokens=0, ms=0, reason="pass" if ok else "id")
        records.append(rec)
        if not ok or group=="A":
            continue
        cache = ROOT/"judge"/(key(query(quote,text))+".json")
        judge = json.loads(cache.read_text())
        rec.update(tokens=judge["tokens"], ms=judge["ms"])
        if not judge["supported"]:
            rec.update(keep=False,reason="judge")
            continue
        if group=="B":
            continue
        excerpts = [dict(citation=token,quote=quote)]
        errors = trusted.verify(dict(text=text,citations=[(doc,chunk)]),excerpts,{token:quote})
        if errors:
            rec.update(keep=False, reason=errors[0])
            continue
        if group in "DEF":
            c = dict(text=text,kind="paper",supported=True,quotes=excerpts)
            audit = dict(claims=[c])
            nli.review(audit)
            if audit["nli"]["checked"] != 1:
                raise RuntimeError(audit["nli"])
            rec.update(ms=rec["ms"]+audit["nli"]["ms"],nli=c["nli"])
            if not c["supported"]:
                rec.update(keep=False,reason="nli")
    return records


def metrics(rows, runs):
    counts = Counter()
    by_type = Counter()
    for row,records in zip(rows,runs,strict=True):
        gold = row["expected"]
        keep = [r["keep"] for r in records]
        if len(keep)==1:
            keep *= len(gold)
        assert len(keep)==len(gold)
        unsafe = any(k and not g for k,g in zip(keep,gold))
        counts["detected"] += int(not all(gold) and not unsafe)
        counts["false_reject"] += int(all(gold) and not all(keep))
        counts["released"] += int(any(keep))
        counts["clean"] += int(any(keep) and not unsafe)
        counts["retained"] += sum(k and g for k,g in zip(keep,gold))
        counts["atoms"] += sum(keep)
        counts["mixed_fixed"] += int(len(gold)>1 and keep==gold)
        counts["exact"] += int(keep==gold)
        by_type[row["category"]] += int(keep==gold)
        for r in records:
            counts["tokens"] += r["tokens"]
            counts["ms"] += r["ms"]
    return dict(counts=counts, exact_by_type=by_type,
                mean_tokens=counts["tokens"]/len(rows),mean_ms=round(counts["ms"]/len(rows),1))


def main():
    os.environ["PAPERAGENT_NLI"]="guard"
    rows = [json.loads(line) for line in (ROOT/"cases.jsonl").read_text(encoding="utf8").splitlines()]
    assert rows == cases() and len(rows)==100
    nli.score("A test sentence.","测试句子")
    report = {}
    for group in "ABCDEF":
        os.environ["PAPERAGENT_NLI"]="observe" if group=="F" else "guard"
        runs = [evaluate(row,group) for row in rows]
        if group in "EF":
            repairs = []
            for row,run in zip(rows,runs):
                if len(run)>1 and any(r["keep"] for r in run) and not all(r["keep"] for r in run):
                    e = row["evidence"]
                    fixed = "。".join(r["text"]+f" [{e['paper_id']}/{e['chunk_id']}]" for r in run if r["keep"])+"。"
                    check = evaluate(dict(row,answer=fixed), group)
                    assert all(r["keep"] for r in check)
                    repairs.append(dict(id=row["id"],original=row["answer"],fixed=fixed,recheck=check))
            (ROOT/f"{group}-repairs.json").write_text(json.dumps(repairs,ensure_ascii=False,indent=2),encoding="utf8")
        report[group] = metrics(rows,runs)
        (ROOT/f"{group}.json").write_text(json.dumps(dict(zip([r["id"] for r in rows],runs)),
                                                   ensure_ascii=False,indent=2),encoding="utf8")
    (ROOT/"summary.json").write_text(json.dumps(report,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
