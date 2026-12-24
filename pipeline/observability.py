"""Loopback-only Langfuse ingestion. Never export prompts, answers or paper text."""
import getpass
import json
import os
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx

BASE = "http://127.0.0.1:3000/api/public"
KEYS = Path.home() / ".paperagent-langfuse"
QUEUE = Path(".paperagent") / "telemetry"
_busy = threading.Lock()


def now():
    return datetime.now(timezone.utc).isoformat()


def client(auth=None):
    keys = auth or json.loads(KEYS.read_text())
    return httpx.Client(base_url=BASE + "/", auth=tuple(keys), timeout=5, trust_env=False)


def configure():
    if not sys.stdin.isatty():
        raise RuntimeError("Run from interactive terminal")
    os.umask(0o077)
    print("PaperAgent - local Langfuse. Both inputs are hidden.")
    while True:
        keys = [getpass.getpass(label + " Key: ").strip() for label in ("Public (pk-lf-...)", "Secret (sk-lf-...)")]
        if not all(k.startswith(prefix) and k.isascii() and k.count(prefix)==1 for k,prefix in zip(keys,("pk-lf-","sk-lf-"))):
            print("Invalid format. Paste each key once.")
            continue
        with client(keys) as c:
            response = c.get("projects")
            if response.status_code != 200:
                print("Project check failed:", response.status_code)
                continue
            projects = response.json()["data"]
            if len(projects)!=1 or "paperagent" not in "".join(ch for ch in projects[0]["name"].lower() if ch.isalnum()):
                print("Use a separate project named PaperAgent. Keys not saved.")
                continue
        tmp = KEYS.with_suffix(".new")
        tmp.write_text(json.dumps(keys))
        tmp.chmod(0o600)
        tmp.replace(KEYS)
        print("PaperAgent project verified. Saved locally.")
        break


def event(kind, body):
    return dict(id=uuid.uuid4().hex, type=kind, timestamp=now(), body=body)


def turn_batch(trace, calls):
    tid = uuid.uuid4().hex
    batch = [event("trace-create", dict(id=tid, name="PaperAgent.QA", timestamp=trace.started_at,
        metadata=dict(status=trace.status, turn=trace.turn_index, local_id=trace.turn_id)))]
    parents = []
    loop_id = uuid.uuid4().hex[:16] if any(s.stage=="Reflect" and s.started_at < s.ended_at
        and any(t.stage=="EvidenceTool" and s.started_at <= t.started_at <= s.ended_at for t in trace.stages)
        for s in trace.stages) else None
    for s in trace.stages:
        sid = loop_id if loop_id and s.stage=="Reflect" else uuid.uuid4().hex[:16]
        parents.append((s.started_at, s.ended_at, sid))
        batch.append(event("span-create", dict(traceId=tid, id=sid, name=s.stage,
            startTime=s.started_at, endTime=s.ended_at, metadata=dict(status=s.status, ms=s.duration_ms),
            level={"error":"ERROR","degraded":"WARNING"}.get(s.status,"DEFAULT"))))
        body=batch[-1]["body"]
        if s.stage=="Harness":
            for key in ("attempts","retries","checkpoint_hits","remaining_estimate"):
                if isinstance(s.output.get(key),int):
                    body["metadata"][key]=s.output[key]
        for key in ("cache_hit","new_chunks","suppressed","prefetch","harness","stop_reason"):
            if key in s.meta:
                body["metadata"][key]=s.meta[key]
        if "harness" in s.meta:
            batch[0]["body"]["metadata"]["harness"]=s.meta["harness"]
        if s.stage=="EvidenceTool":
            if s.meta.get("tool") in {"search_papers","retrieve_chunk"}:
                body["name"]=s.meta["tool"]
            body["tool"]=True
            if loop_id:body["parentObservationId"]=loop_id
        if s.stage=="Reflect" and loop_id:
            body["name"]="EvidenceLoop"
            body["metadata"]["exclusive_ms"]=body["metadata"].pop("ms")
    for c in calls:
        if "started_at" not in c:
            continue
        body = dict(traceId=tid, id=uuid.uuid4().hex[:16], name=c["stage"], model=c["model"],
                    startTime=c["started_at"], endTime=c.get("ended_at",trace.ended_at),
                    level="ERROR" if c["status"]=="error" else "DEFAULT")
        for start,end,sid in parents:
            if start <= c["started_at"] <= end:
                body["parentObservationId"] = sid
                break
        if c.get("input_tokens") is not None:
            body["usage"] = dict(input=c["input_tokens"],output=c["output_tokens"],unit="TOKENS")
        if "attempt" in c:
            body["metadata"]={"attempt":c["attempt"],"error_type":c.get("error_type","")}
        batch.append(event("generation-create", body))
    return batch


def otlp(batch):
    """Encode local records as OTLP/HTTP JSON for Langfuse v4."""
    root = batch[0]["body"]
    rid = batch[0]["id"][:16]
    spans = []
    def nanos(ts):
        return str(int(datetime.fromisoformat(ts).timestamp()*1e9))
    def attrs(values):
        return [{"key":k, "value":{"stringValue":str(v)}} for k,v in values.items()]
    for e in batch:
        if e["type"]=="score-create":
            continue
        b=e["body"]
        is_root=e["type"]=="trace-create"
        start=b.get("startTime",root["timestamp"])
        end=b.get("endTime",start)
        fields={"langfuse.trace.name":root["name"],
                "langfuse.observation.type":"generation" if "model" in b else ("tool" if b.get("tool") else "span"),
                "langfuse.observation.level":b.get("level","DEFAULT")}
        for k,v in b.get("metadata",{}).items():
            fields["langfuse.observation.metadata."+k]=v
            if is_root:fields["langfuse.trace.metadata."+k]=v
        if "model" in b:
            fields["gen_ai.request.model"]=b["model"]
            fields["langfuse.observation.model.name"]=b["model"]
        if "usage" in b:
            fields["langfuse.observation.usage_details"]=json.dumps({k:b["usage"][k] for k in ("input","output")})
        span=dict(traceId=root["id"],spanId=rid if is_root else b["id"],name=b["name"],kind=1,
                  startTimeUnixNano=nanos(start),endTimeUnixNano=nanos(end),attributes=attrs(fields),
                  status={"code":2 if b.get("level")=="ERROR" else 1})
        if not is_root:span["parentSpanId"]=b.get("parentObservationId",rid)
        spans.append(span)
    spans[0]["endTimeUnixNano"]=max(s["endTimeUnixNano"] for s in spans)
    return {"resourceSpans":[{"resource":{"attributes":attrs({"service.name":"paperagent"})},
            "scopeSpans":[{"scope":{"name":"paperagent"},"spans":spans}]}]}


def flush():
    if not KEYS.exists() or not QUEUE.exists():
        return
    with client() as c:
        for path in sorted(QUEUE.glob("*.json"))[:100]:
            batch = json.loads(path.read_text())
            response=c.post("otel/v1/traces",json=otlp(batch))
            response.raise_for_status()
            if response.content and response.json().get("partialSuccess",{}).get("rejectedSpans"):
                raise RuntimeError("OTLP rejected spans")
            scores=[e for e in batch if e["type"]=="score-create"]
            if not scores:
                path.unlink(missing_ok=True)
                continue
            response = c.post("ingestion", json={"batch":scores})
            response.raise_for_status()
            result = response.json()
            if result.get("errors") or len(result.get("successes", [])) != len(scores):
                raise RuntimeError("Ingestion rejected events, keeping local queue")
            path.unlink(missing_ok=True)


def enqueue(batch):
    QUEUE.mkdir(parents=True,exist_ok=True,mode=0o700)
    if len(list(QUEUE.glob("*.json"))) >= 500:
        raise RuntimeError("Telemetry queue full")
    temp = QUEUE / (batch[0]["id"]+".tmp")
    temp.write_text(json.dumps(batch))
    temp.replace(temp.with_suffix(".json"))


def _background_flush():
    if not _busy.acquire(blocking=False):
        return
    try:
        flush()
    except Exception as exc:
        print("Telemetry queued:", type(exc).__name__, file=sys.stderr)
    finally:
        _busy.release()


def publish(trace, calls):
    if os.getenv("PAPERAGENT_TRACE") != "1":
        return
    try:
        enqueue(turn_batch(trace,calls))
        threading.Thread(target=_background_flush, daemon=True).start()
    except Exception as exc:
        print("Telemetry unavailable:", type(exc).__name__, file=sys.stderr)


if __name__ == "__main__":
    if "--setup" in sys.argv:
        configure()
    elif "--flush" in sys.argv:
        flush()
