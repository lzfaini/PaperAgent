from types import SimpleNamespace
import httpx
import pytest
from eval.fault_injection import exercise
from pipeline.resilience import Breakers,Checkpoint,Harness,Paused,transient
from web.store import Store


@pytest.mark.parametrize("stage",["Evidence","Generate","Grounding"])
@pytest.mark.parametrize("failures",[1,2])
def test_resumption(tmp_path,stage,failures):
    r=exercise(tmp_path,stage,failures,True)
    assert r["success"] and r["pending"]==0
    assert r["turns"]==([1] if failures==1 else [0,1])
    assert r["searches"]==1
    assert r["calls"].count(stage)==failures+1
    assert r["calls"].count("Guardrails")==1
    if failures==2:
        assert r["hits"]=={"Evidence":3,"Generate":4,"Grounding":5}[stage]


def test_no_retry_auth_or_invalid():
    h=Harness(Breakers())
    e=RuntimeError()
    e.status_code=401
    with pytest.raises(RuntimeError):
        h.perform("model:m","Generate",{},lambda _:(_ for _ in ()).throw(e))
    assert h.attempts==1 and h.failure
    assert not transient(ValueError())


def test_rate_limit_and_half_open():
    now=[0]
    breaker=Breakers(clock=lambda:now[0])
    def fail(_):
        exc=RuntimeError()
        exc.status_code=429
        exc.response=SimpleNamespace(headers={"retry-after":"45"})
        raise exc
    with pytest.raises(Paused):
        Harness(breaker).perform("model:m","A",{},fail)
    with pytest.raises(Paused):
        breaker.check("model:m")
    breaker.check("tool:search")
    now[0]=46
    assert Harness(breaker).perform("model:m","A",{},lambda _:42)==(42,False)
    assert not breaker.state


def test_exponential_backoff_and_turn_cap():
    waits=[]
    def fail_first(attempt):
        if attempt==1:
            raise httpx.ReadTimeout("injected")
        return 1
    h=Harness(Breakers(),sleep=waits.append)
    for _ in range(2):
        assert h.perform("model:m","A",{},fail_first)==(1,False)
    with pytest.raises(Paused):
        h.perform("model:m","B",{},fail_first)
    assert h.attempts==5 and len(waits)==2
    assert .5<=waits[0]<=1<=waits[1]<=2


def test_read_circuit_and_loop_guard():
    b=Breakers()
    def fail():
        raise ConnectionError()
    for _ in range(2):
        with pytest.raises(Paused):
            Harness(b,sleep=lambda _:None).tool("search_papers",{},fail)
    with pytest.raises(Paused):
        b.check("tool:search_papers")
    h=Harness(b)
    for _ in range(2):
        h.tool("retrieve_chunk",{},lambda:[])
    with pytest.raises(ValueError):
        h.tool("retrieve_chunk",{},lambda:[])
    with pytest.raises(ValueError):
        h.tool("import",{},lambda:[])


def test_budget():
    for h in [Harness(Breakers(),tokens=4),Harness(Breakers(),seconds=0)]:
        with pytest.raises(Paused):
            h.perform("model:m","Generate",{},lambda _:pytest.fail(),estimate=5)
        assert not h.attempts


def test_stale_and_isolated(tmp_path):
    store=Store(tmp_path)
    a,b=[store.create_session()["id"] for _ in range(2)]
    step=Checkpoint(store,a,"one")
    assert step.read("A",{}) is None
    step.save({"result":1})
    assert Checkpoint(store,b,"one").read("A",{}) is None
    assert Checkpoint(store,a,"one").read("A",{})=={"result":1}
    assert Checkpoint(store,a,"two").read("A",{}) is None
    assert Checkpoint(store,a,"one").read("A",{}) is None


def test_eof(monkeypatch):
    import providers
    class Client:
        def with_options(self,**options):
            assert options["max_retries"]==0
            return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw:iter([]))))
    monkeypatch.setattr(providers,"_bailian_client",lambda *args:Client())
    with pytest.raises(ConnectionError):
        list(providers.stream_openai_compat("mock","local","qwen3.8-max","system",[],[],{"_retry_timeout":1}))
