"""Local smoke test, with deliberately perturbed claims. No LLM calls."""
import json
from pathlib import Path
from pipeline.nli import REV, score


def main():
    root = Path("benchmarks")
    row = json.loads((root/"trusted-v1/R-009-before.json").read_text(encoding="utf8"))
    web = next(iter(row["cited_text"].values())).split("GPT-3.5")[0]
    cases = [
        ("Accuracy increased from 70% to 80%.", "准确率从70%提升至80%。",
         "准确率从80%下降至70%。", "模型推理速度提高了。"),
        (web, "GPT-4 使用 CoT 的端到端任务成功率为11.70%。",
         "GPT-4 使用 CoT 的成功率高于人类。", "GPT-4 使用 CoT 的成本比人类低。"),
        ("The model does not retrieve any external documents.",
         "该模型不检索外部文档。", "该模型会检索外部文档。", "该模型使用了十亿个参数。"),
    ]
    rows = []
    for premise, *claims in cases:
        for label, text in zip(["entailment","contradiction","neutral"], claims):
            result = score(premise, text)
            rows.append(dict(premise=premise, text=text, expected=label, **result))
            print(label, result["label"], round(max(result["scores"].values()), 3))
    report = dict(revision=REV, correct=sum(r["label"] == r["expected"] for r in rows), rows=rows)
    (root/"nli-probe.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    main()
