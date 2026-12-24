"""Adapter from the inherited Provider stream API to stage completions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pipeline.prompt_context import prompt_json
from pipeline import trusted
from pipeline.trace import utc_now
from pipeline.usage import estimate_text_tokens
from providers import AssistantTurn, TextChunk, stream


class NativeProviderClient:
    """Expose the repository's streaming Provider as a stage completion client."""

    def __init__(self, config: Mapping[str, Any]):
        self.config = dict(config)
        model = self.config.get("model")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Provider config requires a non-empty model")
        self.model = model.strip()
        self.input_tokens = 0
        self.output_tokens = 0
        self.usage_calls: list[dict[str, Any]] = []
        self.on_event = None
        self.harness = None

    def _emit(self, kind, **data):
        if self.on_event is not None:
            self.on_event({"type": kind, **data})

    def complete(self, stage: str, prompt: str) -> str:
        if not isinstance(stage, str) or not stage.strip():
            raise ValueError("stage must be a non-empty string")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")

        completed: AssistantTurn | None = None
        system = (
            "You are one stage inside a research-paper QA pipeline. "
            f"Execute only the {stage.strip()} contract in the user message. "
            "Never use tools. Follow the stage knowledge policy. Never invent paper evidence or citations."
        )
        if stage == "Generate":
            self._emit("progress", message="正在生成回答")
            if not trusted.enabled():
                self._emit("answer_start")
        elif stage == "Grounding":
            self._emit("progress", message="正在核对回答中的引用和论断")
        for event in self.metered_stream(stage, model=self.model, system=system,
                                         messages=[{"role": "user", "content": prompt}],
                                         tool_schemas=[], config=self.config):
            if stage == "Generate" and isinstance(event, TextChunk):
                if not trusted.enabled():
                    self._emit("answer_delta", text=event.text)
            elif isinstance(event, AssistantTurn):
                completed = event
        if not isinstance(completed.text, str):
            raise TypeError(f"Provider returned non-string text for {stage}")
        return completed.text

    def metered_stream(self, stage: str, **request):
        h=self.harness
        if h is None:
            yield from self._attempt(stage,1,**request)
            return
        from pipeline.resilience import Paused
        inputs={k:request[k] for k in ("system","messages","tool_schemas")}
        estimate=estimate_text_tokens(prompt_json(inputs))
        def invoke(attempt):
            if attempt>1:
                self._emit("progress",message=f"{stage} 连接中断，正在重试")
            request["config"]={**request["config"],"_retry_timeout":max(1,min(120,h.deadline-h.clock()))}
            completed=None
            try:
                for event in self._attempt(stage,attempt,**request):
                    if isinstance(event,AssistantTurn):
                        completed=event
            finally:
                call=self.usage_calls[-1]
                h.remaining-=(call["input_tokens"] if call["input_tokens"] is not None else estimate)+(call["output_tokens"] or 0)
            if completed is None or not isinstance(completed.text,str):
                raise Paused("Incomplete provider response")
            return dict(text=completed.text,tools=completed.tool_calls)
        result,hit=h.perform("model:"+self.model,stage,inputs,invoke,estimate)
        if hit:
            self._emit("progress",message=f"从断点恢复 {stage}")
        # Yield only a completed turn. A broken stream must not execute half a tool
        # or append a second copy of the same answer. Usage is counted by _attempt.
        call=None if hit else self.usage_calls[-1]
        yield AssistantTurn(result["text"],result["tools"],0 if hit else call["input_tokens"] or 0,
                            0 if hit else call["output_tokens"] or 0,
                            usage_reported=hit or call["input_tokens"] is not None)

    def _attempt(self, stage, attempt, **request):
        """Account for one provider request, including intermediate evidence tool turns."""
        prompt = request["system"] + prompt_json(request["messages"]) + prompt_json(request["tool_schemas"])
        call = {"stage": stage, "model": self.model, "input_tokens": None, "output_tokens": None,
                "estimated_input_tokens": estimate_text_tokens(prompt), "status": "error"}
        call["started_at"] = utc_now()
        call["attempt"] = attempt
        self.usage_calls.append(call)
        completed = None
        try:
            for event in stream(**request):
                if isinstance(event, AssistantTurn):
                    completed = event
                    if event.usage_reported:
                        call.update(input_tokens=event.in_tokens, output_tokens=event.out_tokens)
                        cached = getattr(event, "cached_tokens", None)
                        if isinstance(cached, int):
                            call["cached_input_tokens"] = cached
                        self.input_tokens += event.in_tokens
                        self.output_tokens += event.out_tokens
                yield event
            if completed is None:
                raise RuntimeError(f"Provider returned no AssistantTurn for {stage}")
            call["status"] = "completed"
        except Exception as exc:
            call["error_type"] = type(exc).__name__
            call["http_status"] = getattr(exc, "status_code", None)
            call["cause"] = type(exc.__cause__).__name__
            raise
        finally:
            call["ended_at"] = utc_now()
