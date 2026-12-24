"""Read-only context projections. Budgets apply to variable inputs, not output or billing."""
import os
import re
from pipeline.prompt_context import prompt_json
from pipeline.usage import estimate_text_tokens as estimate


def enabled():
    return os.getenv("PAPERAGENT_CONTEXT_V1") == "1"


def size(obj):
    return estimate(prompt_json(obj))


def terms(text):
    words = set(re.findall(r"[a-z0-9][a-z0-9._-]*", text.lower()))
    for run in re.findall(r"[\u3400-\u9fff]+", text):
        words.update(run[i:i+2] for i in range(len(run)-1))
    return words


def ranked(items, keys):
    return sorted(items, key=lambda item: len(keys & terms(item.get("text",""))), reverse=True)


def memory_view(context, keys, limit):
    out = dict(context)
    history = list(context.get("history", []))
    if history:
        out["history"] = history[-2:]
    facts = context.get("recalled_facts", [])
    if facts:
        out["recalled_facts"] = []
        for item in ranked(reversed(facts), keys):
            if item not in out["recalled_facts"] and size(out)+size(item)+2 <= limit:
                out["recalled_facts"].append(item)
    # Older messages stay in pairs. Never invalidate indices in NLU's separate memory.
    for end in range(len(history)-2, 0, -2):
        pair = history[max(0,end-2):end]
        if size(out)+size(pair)>limit:
            break
        out["history"] = pair + out["history"]
    return out


def excerpt(text, keys, allowance):
    if estimate(text) <= allowance:
        return text
    # Split only on sentence boundaries; keep decimals and adjacent conditions intact.
    spans = list(re.finditer(r".+?(?:[.!?](?=\s|$)|[。！？]|$)",text,re.S))
    if not spans or not keys:
        return text
    scores = [len(terms(m[0]) & keys) for m in spans]
    if not max(scores):
        return text
    left = right = scores.index(max(scores))
    while left or right+1<len(spans):
        options = []
        if left:
            options.append((left-1,right))
        if right+1<len(spans):
            options.append((left,right+1))
        feasible = [(i,j) for i,j in options if estimate(text[spans[i].start():spans[j].end()])<=allowance]
        if not feasible:
            break
        left,right = max(feasible,key=lambda ij:sum(scores[ij[0]:ij[1]+1]))
    return text[spans[left].start():spans[right].end()].strip()


def project(context, evidence, nlu):
    query = nlu.get("standalone_query","")
    primary = terms(query+" "+context.get("user_message",""))
    keys = primary | terms(nlu.get("sparse_query_en") or "")
    compare = bool(nlu.get("comparison_targets")) or bool(re.search(r"比较|对比|区别|compare|\bvs\b",query,re.I))
    follow = nlu.get("intent")=="follow_up"
    memory, docs = (850,2300) if compare else (560,1150) if follow else (260,1050)
    view = memory_view(context, primary, memory)
    available = docs+max(0,memory-size(view))
    overhead = size([dict(d,text="") for d in evidence])
    pinned = estimate(evidence[0]["text"]) if evidence else 0
    allowance = max(96,(available-overhead-pinned)//max(1,len(evidence)-1))
    # Paper name alone cannot localize the answer within its own paper.
    reduced = []
    for i,d in enumerate(evidence):
        paper = d.get("citation","").lstrip("[").split("/")[0]
        specific = keys - terms(d.get("title") or "") - terms(paper)
        reduced.append(dict(d,text=excerpt(d["text"],specific,allowance) if i else d["text"]))
    total = size(view)+size(reduced)
    stats = dict(mode="compare" if compare else "follow_up" if follow else "single",
                 memory_budget=memory,evidence_budget=docs,before=size(context)+size(evidence),
                 after=total,over_budget=total>memory+docs,history=len(view.get("history",[])),
                 facts=len(view.get("recalled_facts",[])),shortened=sum(a!=b for a,b in zip(evidence,reduced)))
    return view,reduced,stats
