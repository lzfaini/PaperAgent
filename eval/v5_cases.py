"""Generate deterministic candidate-answer perturbations, not natural traffic."""
import json
from pathlib import Path

ROOT = Path("benchmarks/trusted-v5")
DATA = Path("eval/data/R.jsonl")


def cases():
    refs = {int(r["id"][2:]): r for r in map(json.loads, DATA.read_text(encoding="utf8").splitlines())}
    rows = []
    def add(category, idx, text, source=None, missing=False, custom=None):
        row = refs[source or idx]
        chunk = row["ground_truth_chunk_ids"][0]
        quote = row["support_quote"]
        if custom:
            chunk, quote = custom
        paper = chunk.split(":")[0]
        tag = f"[{paper}/{'absent' if missing else chunk}]"
        rows.append(dict(id=f"V5-{len(rows)+1:03}", category=category, source=row["id"],
                         answer=text+" "+tag+"。", evidence=dict(paper_id=paper,chunk_id=chunk,text=quote),
                         expected=[True,False] if category=="mixed" else [category=="correct"]))

    facts = [
        (4,"GPT-4 在 House Holding 上成功率达到78%","GPT-4 在 House Holding 上未达到78%"),
        (9,"GPT-4 使用 CoT 的成功率为11.70%","GPT-4 使用 CoT 的成功率超过人类"),
        (9,"人类任务成功率为78.24%","人类任务成功率低于 GPT-4"),
        (43,"开发阶段 DS-Agent 配合 GPT-4 在12项任务上成功率为100%","开发阶段 DS-Agent 配合 GPT-4 未能完成全部12项任务"),
        (45,"DS-Agent 部署阶段成本降幅超过90%","DS-Agent 部署阶段成本大幅上升"),
        (53,"OSWorld 中单应用任务占72.6%","OSWorld 的单应用任务占少数"),
        (55,"人类在这八类任务中的表现约为70%","人类在这八类任务中表现差异巨大"),
        (89,"使用 GPT-4o 的 ChatGPT 表现下降37%","使用 GPT-4o 的 ChatGPT 表现提升37%"),
        (89,"使用 GPT-4o 的 Coze 表现下降64%","使用 GPT-4o 的 Coze 表现提升64%"),
        (90,"以轮次为值时召回率平均提高11.3%","以轮次为值时召回率平均下降11.3%"),
        (90,"以会话为值时召回率平均提高6.8%","以会话为值时召回率平均下降6.8%"),
        (1,"AgentBench 定义了八个环境","AgentBench 仅定义了两个环境"),
        (3,"研究者将复杂任务环境封装为 Docker 镜像","研究者没有使用 Docker 镜像"),
        (12,"安装错误的任务实例会被过滤","安装错误的任务实例不会被过滤"),
        (22,"模型解码检索令牌以评估检索效用","模型从不使用检索令牌"),
        (2,"AgentBench 使用基础 CoT 评估大模型",""),
        (3,"不同任务由独立工作进程隔离",""),
        (12,"必须至少有一项测试由失败变为通过",""),
        (83,"实验旨在衡量任务对记忆与长上下文理解的依赖",""),
        (45,"部署阶段 GPT-4 单次运行成本为 $0.1350","")]
    extras = ["训练过程使用八张显卡","数据集每天更新","所有被试都接受过专业训练","每项任务只运行一次",
              "系统采用量化部署","所有任务均提供中文版本","测试持续一个月","模型使用稀疏注意力",
              "实验支持语音输入","检索系统采用向量数据库","索引每小时更新","环境支持移动端",
              "镜像采用 Ubuntu 系统","评估代码使用 Rust 编写","模型采用监督微调"]
    for i,(idx,good,bad) in enumerate(facts):
        add("correct",idx,good)
        if i < 15:
            add("citation",idx,good,source=83 if i<8 else idx,missing=i>=8)
            add("contradiction",idx,bad)
            add("neutral",idx,extras[i])
            add("mixed",idx,good+"，并且"+extras[i])
    for i,wrong in enumerate(["87","17.10","72.84","90","50","76.2","90","73","46","13.1","8.6"]):
        import re
        idx,good,_ = facts[i]
        modified = re.sub(r"[\d.]+%",wrong+"%",good)
        add("number",idx,modified.replace("降幅超过50%","降幅仅为50%"))
    for i,text in [(4,"GPT-4 在 House Holding 上成功率为7.8%"),(9,"人类任务成功率为87.24%"),
                   (90,"以轮次为值时召回率平均提高1.13%"),(89,"使用 GPT-4o 的 Coze 表现下降6.4%")]:
        add("number",i,text)
    chunk = "selfrag:0027:fef9ca7b5f7f"
    raw = json.loads(Path("benchmarks/harness-v4/R-022-after.json").read_text(encoding="utf8"))
    add("scope",22,"Retrieve=Yes 概率在所有输出令牌中归一化",custom=(chunk,raw["cited_text"][chunk][-280:]))
    for i,text in [(43,"DS-Agent 在所有阶段的所有任务上成功率均为100%"),
                   (4,"GPT-4 在 AgentBench 每个数据集上都表现最佳"),
                   (55,"人类在所有可能任务中的表现均约为70%"),
                   (90,"无论采用何种取值方式召回率都平均提高11.3%")]:
        add("scope",i,text)
    return rows


if __name__ == "__main__":
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/"cases.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in cases()),encoding="utf8")
