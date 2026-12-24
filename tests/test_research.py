import threading
import pytest
from fastapi.testclient import TestClient
from pipeline import research
from pipeline.orchestrator import ResearchPipeline
from tests.support import WEB_HEADERS, standard_client, wait_web_job
from web.app import create_app


class Library:
    chunks = {p:dict(paper_id=p, title=p, chunk_id=p, section="Abstract",
                     text=f"{p} requires a handful of demonstrations for each API.") for p in ("one","two")}

    def search(self, query, **kwargs):
        return [self.chunks[kwargs["filters"]["paper_ids"][0]]]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("PAPERAGENT_NLI","off")


def fake(role, task, data, schema):
    if role == "Planner":
        return dict(papers=[dict(id=p,query=p) for p in ("fake","one","one","two")])
    if role == "Reading":
        return dict(index=0, finding="需要少量示例")
    if role == "Reviewer":
        return {k:dict(supported=True, reason="示例") for k in data}
    return dict(text="两篇都需要示例")


def test_parallel_and_scoped():
    barrier = threading.Barrier(2, timeout=3)

    def sync(role,*args):
        if role == "Reading":
            barrier.wait()
        return fake(role,*args)

    result = research.Supervisor(Library(), sync).run("one two")
    assert result.trace.status == "ok"
    assert [r["paper_id"] for r in result.references] == ["one","two"]
    assert "[1] [2]" in result.answer


@pytest.mark.parametrize("invalid",["无需示例", "与先前工作不同", "提升了99%", "假引用[7]"])
def test_bad_claim_blocked_even_when_judge_agrees(invalid):
    def bad(role,*args):
        return dict(text=invalid) if role=="Writer" else fake(role,*args)
    result = research.Supervisor(Library(),bad).run("compare")
    assert invalid not in result.answer
    assert "3/4" in result.answer and result.trace.status=="degraded"


def test_reject_missing_reader():
    def model(role,task,data,output):
        if role=="Reading" and data["paper"]=="two":
            return dict(index=55)
        assert role in ("Planner","Reading")
        return fake(role,task,data,output)
    assert research.Supervisor(Library(), model).run("compare").action=="clarify"


def test_negative_scope_is_not_inferred_from_unrelated_phrase():
    assert research.scope_errors("无需示例", [dict(quote="without hurting its versatility"),
                                          dict(quote="requiring a handful of demonstrations")])


def test_missing_verdict_is_blocked():
    def incomplete(role,*args):
        return {} if role=="Reviewer" else fake(role,*args)
    result = research.Supervisor(Library(),incomplete).run("compare")
    assert "0/4" in result.answer and "两篇都需要示例" not in result.answer


def test_revision_is_reviewed_once():
    def revise(role,task,data,output):
        if role=="Writer" and "approved" not in data:
            return dict(text="无需示例")
        return fake(role,task,data,output)
    result = research.Supervisor(Library(),revise).run("compare")
    assert "4/4" in result.answer and "无需示例" not in result.answer
    assert [s.stage for s in result.trace.stages].count("Reviewer")==2


def test_web_research(tmp_path,monkeypatch):
    monkeypatch.setattr(research,"ollama",fake)
    config = {"model":"deepseek-flash","retrieval":{"corpus_dir":str(tmp_path/"corpus")}}
    def factory(cfg):
        return ResearchPipeline(cfg,client=standard_client(),searcher=Library())
    app = create_app(config,tmp_path/"data",pipeline_factory=factory)
    with TestClient(app,headers=WEB_HEADERS) as client:
        sid = client.post("/api/sessions").json()["id"]
        job = client.post(f"/api/sessions/{sid}/messages",json={"question":"/research one two"}).json()
        result = wait_web_job(client,job)
        assert result["status"]=="completed",result
        assert len(result["result"]["trace"]["stages"])==7
        assert 'data-reference="2"' in result["result"]["answer_html"]
        assert "跨论文比较" in client.get(f"/api/sessions/{sid}").text
