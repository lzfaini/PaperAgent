import json
from pathlib import Path
import pytest
from pipeline.trusted import verify
from pipeline.stages import GenerateStage


def test_selfrag_replay():
    path = Path(__file__).resolve().parents[1] / "benchmarks/harness-v4/R-022-after.json"
    row = json.loads(path.read_text(encoding="utf8"))
    chunk = "selfrag:0027:fef9ca7b5f7f"
    key = f"[selfrag/{chunk}]"
    unit = {"text": row["answer"].split("此外，")[-1].split("参考文献")[0],
            "citations": [("selfrag", chunk)]}
    quotes = [{"citation": key, "quote": "normalized over all output tokens"}]
    source = {key: row["cited_text"][chunk]}
    assert verify(unit, quotes, source) == ["missing_scope:Retrieve"]
    unit["text"] = unit["text"].replace("所有输出", "Retrieve 类别中的所有输出")
    assert verify(unit, quotes, source) == []


original = "The method achieves 80% accuracy."
pair = {"citation": "[p/c]", "quote": original}


@pytest.mark.parametrize("quotes,error", [
    ([], "missing_quote"),
    ([dict(pair, citation="[q/c]")], "wrong_citation"),
    ([dict(pair, quote="The method achieves 95% accuracy.")], "unverified_quote"),
    ([pair], "incomplete_coverage"),
])
def test_quote_checks(quotes, error):
    unit = {"text": "result", "citations": [("p", "c"), ("q", "c")]}
    assert verify(unit, quotes, {"[p/c]": original}) == [error]


@pytest.mark.parametrize("fixed", [True, False])
def test_reaudit(monkeypatch, fixed):
    monkeypatch.setenv("PAPERAGENT_TRUSTED_RAG", "1")
    calls = []

    class Client:
        def complete(self, stage, prompt):
            calls.append(stage)
            if stage == "Generate":
                return "准确率为80% [p/c]。" if fixed and len(calls) > 1 else "准确率为98% [p/c]。"
            return json.dumps({"action": "answer", "claims": [
                {"id": 1, "kind": "paper", "supported": True, "quotes": [pair]}]})

    result = GenerateStage(Client()).run(
        "准确率？", {"intent": "new_search", "standalone_query": "准确率？"},
        {"action": "answer", "sufficient": True},
        [{"paper_id": "p", "chunk_id": "c", "text": original}])
    assert calls == ["Generate", "Grounding"] * 2
    audit = result["grounding_validation"]
    assert "unsupported_percentage" in audit["initial_errors"][0]
    assert audit["valid"] is fixed
    assert "98%" not in result["answer"]
    assert ("80%" in result["answer"]) is fixed


@pytest.mark.parametrize("answer,source,expected", [
    ("11.70%", "Result was 11.7%.", []),
    ("百分之11.7", "Result was 11.70%.", []),
    ("百分之12", "Result was 11.70%.", ["unsupported_percentage"]),
    ("11.7％", "Result was −11.7%.", ["unsupported_percentage"]),
    ("80%", "Result was 80.0%.", []),
])
def test_numeric_equivalence(answer, source, expected):
    unit = {"text": answer, "citations": [("p", "c")]}
    assert verify(unit, [dict(pair, quote=source)], {"[p/c]": source}) == expected


@pytest.mark.parametrize("prefix", ["1", "−", "-", "0."])
def test_clipped_number(prefix):
    quote = "80% of tasks passed."
    unit = {"text": "80%", "citations": [("p", "c")]}
    assert verify(unit, [dict(pair, quote=quote)], {"[p/c]": prefix+quote}) == ["unverified_quote"]


@pytest.mark.parametrize("mode", ["contradiction", "wrong_excerpt", "repeat"])
def test_review_repair(monkeypatch, mode):
    monkeypatch.setenv("PAPERAGENT_TRUSTED_RAG", "1")
    path = Path(__file__).resolve().parents[1] / "benchmarks/trusted-v1/failures/R-022-after-2.json"
    reason = json.loads(path.read_text(encoding="utf8"))["audits"][0]["initial_errors"][0]
    calls = []

    class Client:
        def complete(self, stage, prompt):
            calls.append(stage)
            if stage == "Generate":
                return "准确率为80% [p/c]。"
            claim = dict(id=1, kind="paper", supported=True, quotes=[pair])
            if len(calls) == 2 or mode == "repeat":
                if mode == "wrong_excerpt":
                    claim["quotes"] = [dict(pair, quote="Made up excerpt.")]
                else:
                    claim.update(supported=False, reason=reason)
            return json.dumps(dict(action="answer", claims=[claim]))

    result = GenerateStage(Client()).run(
        "准确率？", {"intent": "new_search", "standalone_query": "准确率？"},
        {"action": "answer", "sufficient": True},
        [{"paper_id": "p", "chunk_id": "c", "text": original}])
    assert calls == ["Generate", "Grounding", "Grounding"]
    audit = result["grounding_validation"]
    assert audit["review_issues"][0]["code"] == (
        "unverified_quote" if mode == "wrong_excerpt" else "inconsistent_review")
    assert audit["valid"] == ("80%" in result["answer"]) == (mode != "repeat")


def test_grounding_preserves_numbered_lists_abbreviations_and_cited_provenance(monkeypatch):
    from pipeline.stages import _split_audit_sentences

    monkeypatch.setenv("PAPERAGENT_TRUSTED_RAG", "1")
    monkeypatch.setenv("PAPERAGENT_ATOMIC", "1")
    monkeypatch.setenv("PAPERAGENT_NLI", "off")

    # Numbered list markers and academic abbreviations must never be shredded into bogus audit units.
    parts = _split_audit_sentences("1. 原文 Fig. 1 与 Ouyang et al. 2022 均支持该方法 [p/c]。2. 该段落直接支持上述核心机制 [p/c]。")
    assert len(parts) == 2
    assert parts[0].startswith("1. 原文 Fig. 1 与 Ouyang et al. 2022")
    assert parts[1].startswith("2. 该段落直接支持")

    source = "The method achieves 80% accuracy on the benchmark."

    class Client:
        def complete(self, stage, prompt):
            if stage == "Generate":
                return "1. 原文支持 80% 准确率 [p/c]。\n2. 该段落直接支持上述主张 [p/c]。"
            # String ID ("1") and cited non_factual provenance assessment must normalize cleanly
            # while STILL enforcing exact quote verification!
            return json.dumps({
                "action": "answer",
                "claims": [
                    {"id": "1", "kind": "Paper", "supported": True,
                     "quotes": [{"citation": "[p/c]", "quote": source}]},
                    {"id": 2, "kind": "non_factual", "supported": True,
                     "quotes": [{"citation": "[p/c]", "quote": source}]},
                ],
            })

    result = GenerateStage(Client()).run(
        "哪一段支持？",
        {"intent": "follow_up", "standalone_query": "哪一段支持？"},
        {"action": "answer", "sufficient": True},
        [{"paper_id": "p", "chunk_id": "c", "text": source}],
    )
    audit = result["grounding_validation"]
    assert audit["valid"] is True
    assert audit["units"] == 2
    assert [c["kind"] for c in audit["claims"]] == ["paper", "paper"]
    assert all(c.get("quotes") for c in audit["claims"])


def test_grounding_allows_cited_limitation_without_quote_while_enforcing_paper_quotes(monkeypatch):
    monkeypatch.setenv("PAPERAGENT_TRUSTED_RAG", "1")
    monkeypatch.setenv("PAPERAGENT_ATOMIC", "1")
    monkeypatch.setenv("PAPERAGENT_NLI", "off")

    source = "The method achieves 80% accuracy on the benchmark."

    class Client:
        def complete(self, stage, prompt):
            if stage == "Generate":
                return "该方法准确率达到 80% [p/c]。\n所给片段未提及训练耗时 [p/c]。"
            # Verify the strict prompt explicitly includes quotes in its JSON template.
            assert '"quotes":[{"citation":"[paper/chunk]"' in prompt
            return json.dumps({
                "action": "partial_answer",
                "claims": [
                    {"id": 1, "kind": "paper", "supported": True,
                     "quotes": [{"citation": "[p/c]", "quote": source}]},
                    {"id": 2, "kind": "limitation", "supported": True},
                ],
            })

    result = GenerateStage(Client()).run(
        "准确率与训练耗时？",
        {"intent": "new_search", "standalone_query": "准确率与训练耗时？"},
        {"action": "partial_answer", "sufficient": False,
         "answerable_information": "准确率", "missing_information": "训练耗时"},
        [{"paper_id": "p", "chunk_id": "c", "text": source}],
    )
    audit = result["grounding_validation"]
    assert audit["valid"] is True
    assert audit["failure_type"] is None
    assert [c["kind"] for c in audit["claims"]] == ["paper", "limitation"]
