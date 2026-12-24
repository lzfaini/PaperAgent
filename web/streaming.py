"""In-memory snapshots for active jobs; reconnecting clients receive the latest state."""

import asyncio
import copy
import json
from threading import Lock
from time import monotonic

from web.presentation import streaming_answer_html


def _empty_research():
    return {
        "route_reason": "",
        "stage": "planner",
        "papers": [],
        "comparison": "",
        "comparison_supported": None,
        "summary": "",
        "summary_revised": False,
        "summary_supported": None,
        "review": None,
    }


def _apply_research_stage(state, event):
    stage = event.get("stage", "")
    if stage == "route":
        state["route_reason"] = str(event.get("reason") or "")
        state["stage"] = "planner"
    elif stage == "plan":
        state["stage"] = "search"
        state["papers"] = [
            {
                "id": str(item.get("id") or ""),
                "title": str(item.get("title") or item.get("id") or ""),
                "query": str(item.get("query") or ""),
                "status": "searching",
                "finding": "",
                "quote": "",
                "quotes": [],
                "section": "",
                "ms": None,
                "supported": None,
            }
            for item in event.get("papers", [])
        ]
    elif stage == "search":
        state["stage"] = "reading"
        hit_ids = {str(pid) for pid in event.get("paper_ids", [])}
        for paper in state["papers"]:
            paper["status"] = "reading" if paper["id"] in hit_ids else "missed"
    elif stage == "reading_card":
        pid = str(event.get("paper_id") or "")
        paper = next((item for item in state["papers"] if item["id"] == pid), None)
        if paper is None:
            paper = {
                "id": pid,
                "title": str(event.get("title") or pid),
                "query": "",
                "status": "reading",
                "finding": "",
                "quote": "",
                "quotes": [],
                "section": "",
                "ms": None,
                "supported": None,
            }
            state["papers"].append(paper)
        if event.get("title"):
            paper["title"] = str(event["title"])
        paper["status"] = str(event.get("status") or "done")
        paper["finding"] = str(event.get("finding") or "")
        paper["quote"] = str(event.get("quote") or "")
        paper["quotes"] = [
            {"section": str(item.get("section") or ""), "quote": str(item.get("quote") or "")}
            for item in (event.get("quotes") or [])
            if isinstance(item, dict) and item.get("quote")
        ]
        paper["section"] = str(event.get("section") or "")
        paper["ms"] = event.get("ms")
    elif stage == "reading_done":
        state["stage"] = "comparison"
        by_id = {item["id"]: item for item in state["papers"]}
        ordered = []
        for card in event.get("cards", []):
            pid = str(card.get("paper_id") or "")
            paper = by_id.get(pid) or {
                "id": pid,
                "title": str(card.get("title") or pid),
                "query": "",
                "status": "done",
                "finding": "",
                "quote": "",
                "quotes": [],
                "section": "",
                "ms": None,
                "supported": None,
            }
            if card.get("title"):
                paper["title"] = str(card["title"])
            paper["status"] = str(card.get("status") or "done")
            paper["finding"] = str(card.get("finding") or "")
            paper["quote"] = str(card.get("quote") or "")
            paper["quotes"] = [
                {"section": str(item.get("section") or ""), "quote": str(item.get("quote") or "")}
                for item in (card.get("quotes") or [])
                if isinstance(item, dict) and item.get("quote")
            ]
            paper["section"] = str(card.get("section") or "")
            paper["ms"] = card.get("ms")
            ordered.append(paper)
        if ordered:
            state["papers"] = ordered
    elif stage == "comparison":
        state["comparison"] = str(event.get("text") or "")
        state["stage"] = "writer"
    elif stage == "summary":
        state["summary"] = str(event.get("text") or "")
        state["summary_revised"] = bool(event.get("revised"))
        state["summary_supported"] = None
        state["stage"] = "reviewer"
    elif stage == "review":
        revising = bool(event.get("revising"))
        state["review"] = {
            "approved": int(event.get("approved", 0)),
            "total": int(event.get("total", 0)),
            "revising": revising,
        }
        state["stage"] = "revising" if revising else "done"
        paper_supported = event.get("paper_supported") or {}
        for paper in state["papers"]:
            if paper["id"] in paper_supported:
                paper["supported"] = bool(paper_supported[paper["id"]])
        if "comparison_supported" in event and event["comparison_supported"] is not None:
            state["comparison_supported"] = bool(event["comparison_supported"])
        if "summary_supported" in event and event["summary_supported"] is not None:
            state["summary_supported"] = bool(event["summary_supported"])
    else:
        raise ValueError(f"Unknown research stage: {stage}")


class LiveJob:
    def __init__(self):
        self._lock = Lock()
        self._started = monotonic()
        self._revision = 0
        self._answer = ""
        self._acknowledgement = ""
        self._progress = []
        self._research = None
        self._finished = False

    def publish(self, event):
        with self._lock:
            kind = event["type"]
            if kind == "answer_start":
                self._answer = ""
            elif kind == "answer_delta":
                self._answer += event["text"]
            elif kind == "answer_replace":
                self._answer = event["text"]
            elif kind == "acknowledgement":
                self._acknowledgement = event["text"]
            elif kind == "progress":
                message = event["message"]
                if self._progress and self._progress[-1]["message"] == message:
                    return
                self._progress.append({"message": message, "elapsed_ms": round((monotonic() - self._started) * 1000)})
            elif kind == "research_stage":
                if self._research is None:
                    self._research = _empty_research()
                _apply_research_stage(self._research, event)
            else:
                raise ValueError(f"Unknown live event: {kind}")
            self._revision += 1

    def finish(self):
        with self._lock:
            self._finished = True
            self._revision += 1

    def snapshot(self, after=-1):
        with self._lock:
            if self._revision == after:
                return None
            text = self._answer
            value = {"revision": self._revision, "acknowledgement": self._acknowledgement,
                     "progress": list(self._progress), "finished": self._finished,
                     "research": copy.deepcopy(self._research)}
        # Render at delivery time, outside the lock, rather than once per model token.
        value["answer_html"] = streaming_answer_html(text)
        return value


def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def job_events(request, live, final_job):
    revision, last_sent = -1, monotonic()
    while not await request.is_disconnected():
        value = live.snapshot(revision) if live is not None else None
        if live is None or (value and value["finished"]):
            yield sse("complete", final_job())
            return
        if value is not None:
            revision = value["revision"]
            yield sse("snapshot", value)
            last_sent = monotonic()
        elif monotonic() - last_sent > 15:
            yield ": keep-alive\n\n"
            last_sent = monotonic()
        await asyncio.sleep(0.1)
