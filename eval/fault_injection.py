"""Offline, deterministic provider interruption tests through the real web worker."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from providers import AssistantTurn,TextChunk
from pipeline.orchestrator import ResearchPipeline
from pipeline.resilience import Harness
from tests.support import standard_client,EVIDENCE
from web.app import Workspace
from web.streaming import LiveJob
from web.store import Store


def exercise(root,stage,failures,enabled):
    calls=[]
    outputs=standard_client().values
    nlu=json.loads(outputs["NLU"][0])
    outputs["NLU"]=[json.dumps(dict(nlu,sparse_query_en="method",knowledge_mode="paper"))]
    outputs["Evidence"]=[json.dumps(dict(action="answer",evidence_ids=["c1"],reason="direct",
                                     answerable_information="method",missing_information=""))]
    outputs["Grounding"]=[json.dumps(dict(action="answer",claims=[dict(id=1,kind="paper",
        supported=True,quotes=[dict(citation="[p1/c1]",quote=EVIDENCE["text"])])]))]

    def stream(**req):
        name="Evidence" if req["system"].startswith("Collect evidence") else req["system"].split("Execute only the ")[1].split()[0]
        calls.append(name)
        if name==stage and calls.count(name)<=failures:
            yield TextChunk("incomplete draft")
            raise httpx.RemoteProtocolError("simulated interrupted stream")
        yield AssistantTurn(outputs[name][0],[],100,10)

    class Search:
        config=SimpleNamespace(result_top_k=5)
        count=0
        def search(self,*args,**kwargs):
            self.count+=1
            return [EVIDENCE]
    search=Search()
    config=dict(model="qwen/qwen3.8-max",retrieval=dict(corpus_dir=str(root/"corpus")))
    def factory(cfg):
        return ResearchPipeline.with_native_provider(cfg,searcher=search)
    store=Store(root)
    sid=store.create_session()["id"]
    payload={"question":"Explain the method in Paper One"}
    statuses=[]
    reads=[]
    with patch.dict(os.environ,PAPERAGENT_RESILIENCE=str(int(enabled)),PAPERAGENT_HARNESS="1",
                    PAPERAGENT_TRACE="0",PAPERAGENT_NLI="off",PAPERAGENT_TRUSTED_RAG="1"), \
            patch("pipeline.client.stream",stream),patch("web.app.Harness",lambda *a:Harness(*a,sleep=lambda delay:None)):
        for _ in range(2 if enabled else failures+1):
            if not enabled and statuses:
                # Restart from an identical clean conversation, without checkpoints.
                sid=store.create_session()["id"]
            app=Workspace(config,root,pipeline_factory=factory)
            job=store.add_job("chat",payload,sid)
            app.live_jobs[job]=LiveJob()
            app.run(job,"chat",payload,sid)
            app.executor.shutdown()
            outcome=store.job(job)
            statuses.append(outcome["status"])
            saved=json.loads(store.session(sid)["state"])
            reads.append(saved.get("turn_count",0))
            if enabled and outcome["status"]!="error":
                break
    with store.connect() as db:
        pending=db.execute("SELECT count(*) FROM qa_steps").fetchone()[0]
    answer=(saved.get("messages") or [{}])[-1].get("content","")
    return dict(stage=stage,injected=failures,harness=enabled,success="The method is supported" in answer,
                calls=calls,searches=search.count,statuses=statuses,turns=reads,pending=pending,
                hits=(outcome.get("result") or {}).get("usage",{}).get("checkpoint_hits",0))


def main():
    results=[]
    for stage in ("Evidence","Generate","Grounding"):
        for failures in (1,2):
            for enabled in (False,True):
                with TemporaryDirectory() as tmp:
                    result=exercise(Path(tmp),stage,failures,enabled)
                    print(result,flush=True)
                    results.append(result)
    folder=Path("benchmarks/stability")
    folder.mkdir(exist_ok=True)
    (folder/"faults.json").write_text(json.dumps(results,indent=2))
    lines=["# Agent Harness 故障回放","",
           "在临时 SQLite 工作区调用真实 Web worker 和问答流水线，搜索与模型返回固定样本。"
           "在返回部分文本后注入 RemoteProtocolError，关闭等待。每次重新提交都重新创建 Workspace。"
           "对照组从相同的空白对话重新开始，实验组在同一会话使用自动重试或重发恢复。"
           "每个组合只跑一次。以正确答案作为成功条件，不用 HTTP 状态或作业完成标志替代。","",
           "|阶段|中断次数|从头重跑调用|Harness 调用|从头重跑搜索|Harness 搜索|断点命中|",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for a,b in zip(results[::2],results[1::2]):
        assert a["success"] and b["success"] and b["searches"]==1
        assert b["pending"]==0 and b["turns"]==([1] if b["injected"]==1 else [0,1])
        lines.append(f"|{a['stage']}|{a['injected']}|{len(a['calls'])}|{len(b['calls'])}|{a['searches']}|{b['searches']}|{b['hits']}|")
    lines+=["","调用数含失败请求，未模拟服务商内部重试、计费或真实延迟。故障位置和恢复顺序由测试指定，"
            "不能由此推算生产成功率。WSL 项目目录运行 bash scripts/antigravity.sh faults 复现。","",
            "默认启动脚本在本地论文问答开启。每个请求最多重试一次，每次提交共享两次重试额度。"
            "只读工具或模型连续三次暂时性失败后熔断 30 秒，数值 Retry-After 可延长等待。单次提交最多 24 次模型和只读工具尝试，"
            "180 秒与 50000 Token 为请求前检查的软预算，不会强制中止已经发出的推理。",
            "","同一会话重发原问题时，按会话状态、配置、资料索引与各步输入摘要恢复。"
            "成功步骤的输出保存在本地 workspace.sqlite3 的 qa_steps 表，含模型回答和论文片段，不保存密钥。"
            "每条有效一小时，下一次开启断点时清理过期行。成功提交、删除会话或同会话改问其他问题会清除或替换旧断点。"
            "联网及修改偏好的请求不进入此恢复路径。重发可能产生新的模型费用。"]
    (folder/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
