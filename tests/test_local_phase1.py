import json
import httpx
from pipeline import observability as obs
from pipeline.trace import TurnTrace
from eval.local_baseline import measure


def test_scores():
    assert measure([], ["target"]) == dict(hit5=0, recall5=0, ndcg5=0)
    assert measure(["target"], ["target"])["ndcg5"] == 1
    assert measure(["other","target"], ["target","missing"])["recall5"] == 0.5
    assert measure(list("abcdef"), ["f"])["hit5"] == 0


def test_private_trace():
    trace=TurnTrace(1,"PRIVATE")
    s=trace.record("Generate","PRIVATE","PRIVATE",3,error="PRIVATE")
    trace.finish()
    batch=obs.turn_batch(trace,[dict(stage="Generate",started_at=s.started_at,ended_at=s.ended_at,
        status="completed",model="test",input_tokens=3,output_tokens=8)])
    assert "PRIVATE" not in json.dumps(batch)
    assert batch[2]["body"]["parentObservationId"]==batch[1]["body"]["id"]
    assert batch[2]["body"]["usage"]["output"]==8


def test_retry(monkeypatch,tmp_path):
    monkeypatch.setattr(obs,"KEYS",tmp_path)
    monkeypatch.setattr(obs,"QUEUE",tmp_path)
    batch=[obs.event("trace-create",{"name":"test","id":"a"*32,"timestamp":obs.now()})]
    obs.enqueue(batch)
    for status in [503,207]:
        def transport(req):
            assert json.loads(req.content)==obs.otlp(batch)
            return httpx.Response(status,json={"successes":[{}],"errors":[]})
        monkeypatch.setattr(obs,"client",lambda:httpx.Client(base_url="http://localhost",transport=httpx.MockTransport(transport)))
        obs._background_flush()
        assert len(list(tmp_path.glob("*.json")))==int(status==503)
