"""Attach reviewed scores to existing local Langfuse traces, without uploading text."""
import json
from pathlib import Path
import sys
import uuid
from pipeline.observability import client, event

def main(root):
    labels=json.loads((root/"review.json").read_text())
    mapping={}
    with client() as c:
        params=dict(fields="core,basic,metadata",limit=100)
        for _ in range(6):
            page=c.get("v2/observations",params=params).raise_for_status().json()
            for t in page['data']:
                if t.get("name")=="PaperAgent.QA":
                    mapping[t["metadata"].get("local_id")]=t["traceId"]
            cursor=page.get("meta",{}).get("cursor")
            if not cursor:
                break
            params["cursor"]=cursor
        batch=[]
        traces={}
        for f in sorted(root.glob("R-*.json")):
            d=json.loads(f.read_text())
            tid=mapping[d["trace"]]
            traces[f.stem]=tid
            a=labels.get(f.stem,{})
            assert set(a)==set(d["citations"])
            scores={"harness-enabled":int(d["version"]=="after"), "qa-answered":int(d["action"]=="answer" and bool(a)),
                    "qa-seconds":d["seconds"], "qa-tokens":d["usage"]["total_tokens"],
                    "qa-gold-hit":int(bool(set(a)&set(d["gold"])))}
            if a:
                scores["qa-citation-support"]=sum(item["supported"] for item in a.values())/len(a)
            for name,value in scores.items():
                sid=uuid.uuid5(uuid.NAMESPACE_URL,tid+name).hex
                batch.append(event("score-create",dict(id=sid,traceId=tid,name=name,value=value)))
        (root/"traces.json").write_text(json.dumps(traces,indent=2))
        response=c.post("ingestion",json={"batch":batch}).raise_for_status().json()
        assert len(response["successes"])==len(batch) and not response["errors"]
        print(len(traces),"traces",len(batch),"scores")

if __name__=="__main__":
    main(Path(sys.argv[1]))
