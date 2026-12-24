"""One explicit paid Qwen web smoke test against the bundled public SWE-bench paper."""
import time
import httpx

def main():
    with httpx.Client(base_url="http://127.0.0.1:8001/api/",headers={"X-PaperAgent":"workspace"},
                      timeout=30,trust_env=False) as c:
        status=c.get("status").raise_for_status().json()
        print(status,flush=True)
        if status["model"]!="qwen/qwen3.8-max" or not status["api_key_ready"]:
            raise RuntimeError("Check the PaperAgent model")
        papers=c.get("papers").raise_for_status().json()
        if not any(x["id"]=="swebench" and x["indexed"] and x["has_original"] for x in papers):
            raise RuntimeError("Original and index required")
        sid=c.post("sessions").raise_for_status().json()["id"]
        question="请根据论文库里的 SWE-bench 论文，说明它是怎样通过执行式过滤筛选任务实例的？请引用论文原文依据。"
        job=c.post(f"sessions/{sid}/messages",json={"question":question,"online_enabled":False}).raise_for_status().json()
        print("session",sid,"job",job["id"],flush=True)
        for _ in range(360):
            time.sleep(1)
            job=c.get("jobs/"+job["id"]).raise_for_status().json()
            if job["status"] not in {"running","queued"}:break
        if job["status"]!="completed": raise RuntimeError(job["status"])
        r=job["result"]
        print(r["answer_html"][:450])
        for ref in r["references"]:
            print(ref["paper_id"],ref["pages"],"locations",len(ref["locations"]))
        print({k:v for k,v in r["usage"].items() if k!="calls"})
        again=c.get("sessions/"+sid).raise_for_status().json()
        assert again["turns"][0]["result"]["references"]==r["references"]
        assert any(ref["paper_id"]=="swebench" and ref["locations"] for ref in r["references"])
        assert c.get("papers/swebench/original").raise_for_status().content.startswith(b"%PDF")
        print("citation, PDF and session reload OK")

if __name__=="__main__":
    main()
