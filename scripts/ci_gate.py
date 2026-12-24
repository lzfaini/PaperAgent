"""One-click offline CI quality gate for PaperAgent.

Runs 6 deterministic, zero-cloud-cost engineering gates:
  1. secrets_and_model_hygiene  — scans active code for leaked keys & retired models
  2. frontend_security_and_csp  — checks XSS safety (zero innerHTML in live research) & CSP/CSRF headers
  3. prompt_registry_integrity  — verifies all 13 production prompts match locked SHA-256 manifest & changelog
  4. offline_agent_invariants   — verifies Reflect isolation replay, Atomic NLI, 80-paper disambiguation/routing & Bailian model lock
  5. benchmark_artifact_integrity — validates published benchmark JSON snapshots & accounting invariants
  6. pytest_offline_regression  — executes the full offline pytest regression suite

Usage:
  python scripts/ci_gate.py [--fast] [--json]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SECRET_PATTERNS = [
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
]
RETIRED_MODEL_RE = re.compile(r"qwen3\.7-plus", re.I)

RUNTIME_GLOBS = (
    "providers.py",
    "start.py",
    "agent.py",
    "config.py",
    "research_cli.py",
    "pipeline/*.py",
    "retrieval/*.py",
    "corpus/*.py",
    "web/*.py",
    "web/static/*.js",
    "web/static/*.html",
    "scripts/antigravity.sh",
    "Run*.cmd",
)


@dataclass
class GateResult:
    name: str
    passed: bool
    seconds: float
    detail: str


def _iter_runtime_files() -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    for pattern in RUNTIME_GLOBS:
        for path in sorted(ROOT.glob(pattern)):
            if path.is_file() and path not in seen:
                seen.add(path)
                files.append(path)
    return files


def gate_secrets_and_hygiene() -> str:
    hits: list[str] = []
    files = _iter_runtime_files()
    for path in files:
        text = path.read_text(encoding="utf-8", errors="ignore")
        rel = path.relative_to(ROOT).as_posix()
        for pat in SECRET_PATTERNS:
            if pat.search(text):
                hits.append(f"secret pattern in {rel}")
        if RETIRED_MODEL_RE.search(text):
            hits.append(f"retired model qwen3.7-plus in {rel}")
    if hits:
        raise AssertionError("; ".join(hits))
    return f"scanned {len(files)} runtime files: 0 leaked secrets, 0 retired model refs"


def gate_frontend_security_and_csp() -> str:
    app_js = (ROOT / "web" / "static" / "app.js").read_text(encoding="utf-8")
    start = app_js.index("function renderLiveResearch(")
    end = app_js.index("function showLiveSnapshot(")
    body = app_js[start:end]
    if "innerHTML" in body:
        raise AssertionError("renderLiveResearch must not use innerHTML (XSS guard)")

    web_app = (ROOT / "web" / "app.py").read_text(encoding="utf-8")
    for required in ("Content-Security-Policy", "X-Content-Type-Options", "x-paperagent"):
        if required not in web_app:
            raise AssertionError(f"missing web security header/guard: {required}")

    js_files = sorted((ROOT / "web" / "static").glob("*.js"))
    node = shutil.which("node")
    if node:
        for js in js_files:
            proc = subprocess.run([node, "--check", str(js)], capture_output=True, text=True)
            if proc.returncode != 0:
                raise AssertionError(f"JS syntax error in {js.name}: {proc.stderr.strip()}")
        js_note = f"{len(js_files)} JS files syntax-checked via node"
    else:
        for js in js_files:
            src = js.read_text(encoding="utf-8")
            if not src.strip():
                raise AssertionError(f"empty JS file: {js.name}")
        js_note = f"{len(js_files)} JS files verified (node unavailable, skipped --check)"
    return f"zero innerHTML in live research, CSP/CSRF present, {js_note}"


def gate_prompt_registry_integrity() -> str:
    from pipeline.prompt_registry import verify_registry

    info = verify_registry()
    return (
        f"locked {info['count']} prompts "
        f"(multi={info['multi_agent']}, single={info['single_agent']}, manifest={info['manifest_hash']})"
    )


def gate_offline_agent_invariants() -> str:
    from eval.reflect_replay import fixture, replay
    from eval.scale_80 import DISAMBIGUATION_CASES
    from pipeline import atomic, research, trusted
    from pipeline.router import route_query
    from providers import AssistantTurn, stream as provider_stream

    # 1. Single-agent Reflect isolation replay (tool-inertia crash vs isolated recovery)
    record, chunks = fixture()
    before = replay(record, chunks, lambda kw: (_ for _ in ()).throw(AssertionError("unexpected")), enabled=False)
    assert before["decision"]["reason"] == "model requested tools during the final tool-free turn"
    after = replay(
        record,
        chunks,
        lambda kw: AssistantTurn(
            json.dumps(dict(action="answer", reason="direct", missing_information="",
                            evidence_ids=["selfrag:0004:6b66557d0f52", "toolformer:0001:3c577cb0e159"])),
            [], 10, 4,
        ),
    )
    assert after["decision"]["action"] == "answer" and after["meta"]["isolated_decision"]

    # 2. Trusted RAG + Atomic attribution (same-paper multi-passage grouping + #29 joint expansion)
    q1 = dict(citation="[selfrag/c1]", quote="SELF-RAG uses reflection tokens.")
    q2 = dict(citation="[selfrag/c2]", quote="SELF-RAG improves PopQA by 15%.")
    q3 = dict(citation="[reflexion/c1]", quote="Reflexion reinforces agents without updating weights.")
    units = atomic.decompose_attributed(
        "Self-RAG 使用反思标记，而 Reflexion 通过语言反馈强化智能体，两者均避免直接更新权重。",
        [q1, q2, q3],
    )
    assert [(u["paper_id"], u["kind"], len(u["quotes"])) for u in units] == [
        ("selfrag", "single", 2),
        ("reflexion", "single", 1),
        ("selfrag", "joint_expanded", 2),
        ("reflexion", "joint_expanded", 1),
    ]
    assert "unsupported_percentage" in trusted.verify(
        dict(text="准确率提升 99%", citations=[("p1", "c1")]),
        [dict(citation="[p1/c1]", quote="Accuracy improves slightly on the benchmark.")],
        {"[p1/c1]": "Accuracy improves slightly on the benchmark."},
    )
    assert research.scope_errors("无需示例", [dict(quote="requires a handful of demonstrations")])

    # 3. Bailian exclusive qwen/qwen3.8-max runtime lock
    blocked = False
    try:
        next(provider_stream("qwen/qwen3.7-plus", "sys", [{"role": "user", "content": "hi"}], [], {}))
    except ValueError:
        blocked = True
    assert blocked, "retired qwen/qwen3.7-plus was not rejected"

    # 4. 80/160-paper sister-paper disambiguation & auto-router gate
    db_path = Path.home() / "antigravity-runtime" / ".paperagent" / "workspace.sqlite3"
    if db_path.is_file():
        db = sqlite3.connect(db_path)
        try:
            catalog = {r[0]: json.loads(r[1]).get("title", "")
                       for r in db.execute("SELECT id, metadata FROM papers").fetchall()}
        finally:
            db.close()
        if len(catalog) >= 160:
            from eval.scale_160 import DISAMBIGUATION_CASES_160
            for q, exp_ids, exp_route in DISAMBIGUATION_CASES_160:
                dec = route_query(q, catalog)
                assert set(dec["named"]) == set(exp_ids), f"entity mismatch on {q}: {dec['named']} vs {exp_ids}"
                assert dec["route"] == exp_route, f"route mismatch on {q}: {dec['route']} vs {exp_route}"
            router_note = f"160-paper disambiguation/routing {len(DISAMBIGUATION_CASES_160)}/{len(DISAMBIGUATION_CASES_160)}"
        elif len(catalog) >= 80:
            for q, exp_ids, exp_route in DISAMBIGUATION_CASES:
                dec = route_query(q, catalog)
                assert set(dec["named"]) == set(exp_ids), f"entity mismatch on {q}: {dec['named']} vs {exp_ids}"
                assert dec["route"] == exp_route, f"route mismatch on {q}: {dec['route']} vs {exp_route}"
            router_note = f"80-paper disambiguation/routing {len(DISAMBIGUATION_CASES)}/{len(DISAMBIGUATION_CASES)}"
        else:
            router_note = f"runtime catalog has {len(catalog)} papers (<80, skipped matrix)"
    else:
        mini_catalog = {
            "sam": "Segment Anything",
            "sam2": "SAM 2: Segment Anything in Images and Videos",
            "flashattention": "FlashAttention: Fast and Memory-Efficient Exact Attention",
            "flashattention2": "FlashAttention-2: Faster Attention with Better Parallelism",
            "llava": "Visual Instruction Tuning",
            "llava15": "Improved Baselines with Visual Instruction Tuning",
        }
        assert route_query("SAM 2 的视频分割核心机制是什么？", mini_catalog)["named"] == ["sam2"]
        assert route_query("比较 SAM 和 SAM 2 的架构差异", mini_catalog)["route"] == "multi_agent"
        assert route_query("FlashAttention-2 相比第一代有哪些改进？", mini_catalog)["named"] == ["flashattention2"]
        router_note = "portable sister-paper disambiguation 3/3 (CI checkout without local 80-paper DB)"

    return f"Reflect replay OK, Atomic/Trusted OK, Bailian lock OK, {router_note}"


def gate_benchmark_artifact_integrity() -> str:
    checks = []
    cloud_path = ROOT / "benchmarks" / "multi-v3" / "cloud-qwen38-max" / "metrics.json"
    if cloud_path.is_file():
        cloud = json.loads(cloud_path.read_text(encoding="utf-8"))
        assert cloud["B"]["dual"] == 4 and cloud["B"]["n"] == 4
        checks.append("cloud-qwen38-max(B=4/4)")

    scale_path = ROOT / "benchmarks" / "scale-80" / "metrics.json"
    if scale_path.is_file():
        scale = json.loads(scale_path.read_text(encoding="utf-8"))
        assert scale["suite1_disambiguation"]["after_entity_match"] == 30
        assert scale["suite1_disambiguation"]["after_route_acc"] == 30
        assert scale["suite2_retrieval"]["hybrid"]["hit1"] == 24
        assert scale["suite3_catalog_retention"]["pinned_full_retention"] == 12
        checks.append("scale-80(30/30,24/24,12/12)")

    scale160_path = ROOT / "benchmarks" / "scale-160" / "metrics.json"
    if scale160_path.is_file():
        s160 = json.loads(scale160_path.read_text(encoding="utf-8"))
        assert s160["paper_count"] == 160
        assert s160["suite1_disambiguation"]["after_entity_match"] == 45
        assert s160["suite1_disambiguation"]["after_route_acc"] == 45
        assert s160["suite2_retrieval"]["hybrid"]["hit1"] == 32
        assert s160["suite3_open_topic_diversity"]["quota_family_recall_pct"] > s160["suite3_open_topic_diversity"]["naive_family_recall_pct"]
        assert s160["suite4_pinned_retention"]["pinned_full_retention"] == 16
        checks.append(
            f"scale-160(45/45,32/32,div={s160['suite3_open_topic_diversity']['naive_avg_distinct_papers']}->{s160['suite3_open_topic_diversity']['quota_avg_distinct_papers']})"
        )

    mp_path = ROOT / "benchmarks" / "multi-v3" / "multi-passage" / "metrics.json"
    if mp_path.is_file():
        mp = json.loads(mp_path.read_text(encoding="utf-8"))
        assert mp["summary"]["multi_passage"]["nli_blocked"] == 0
        assert mp["summary"]["multi_passage"]["covers_both_and_supported"] >= 2
        checks.append(f"multi-passage(2-dim={mp['summary']['multi_passage']['covers_both_and_supported']}/8,nli_fp=0)")

    v32_path = ROOT / "benchmarks" / "multi-v3" / "cloud-v32-verify" / "metrics.json"
    if v32_path.is_file():
        v32 = json.loads(v32_path.read_text(encoding="utf-8"))
        c1, c2 = v32["cases"][0], v32["cases"][1]
        assert c1["status"] == "ok" and c1["multi_passage_selected_papers"] == 2
        assert c1["memory_facts_written"] == 4 and c2["direct_retrieve_hit"] is True
        checks.append(f"cloud-v32(C1=ok,top2=2/2,ttft={c1['ttft_first_reading_card_s']}s/{c1['total_seconds']}s,C2_hit=True)")

    if not checks:
        raise AssertionError("no benchmark metrics.json artifacts found")
    return "verified " + ", ".join(checks)


def gate_pytest_regression() -> str:
    env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "PAPERAGENT_TRACE": "0",
    }
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    summary_line = next(
        (line.strip() for line in reversed((proc.stdout + "\n" + proc.stderr).splitlines()) if line.strip()),
        "",
    )
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-25:])
        raise AssertionError(f"pytest failed (exit {proc.returncode}):\n{tail}")
    return summary_line


def run_gates(*, fast: bool = False) -> list[GateResult]:
    plan = [
        ("secrets_and_model_hygiene", gate_secrets_and_hygiene),
        ("frontend_security_and_csp", gate_frontend_security_and_csp),
        ("prompt_registry_integrity", gate_prompt_registry_integrity),
        ("offline_agent_invariants", gate_offline_agent_invariants),
        ("benchmark_artifact_integrity", gate_benchmark_artifact_integrity),
    ]
    if not fast:
        plan.append(("pytest_offline_regression", gate_pytest_regression))

    results: list[GateResult] = []
    for name, fn in plan:
        t0 = time.perf_counter()
        try:
            detail = fn()
            results.append(GateResult(name=name, passed=True, seconds=round(time.perf_counter() - t0, 2), detail=detail))
        except Exception as exc:
            results.append(GateResult(name=name, passed=False, seconds=round(time.perf_counter() - t0, 2), detail=str(exc)))
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="PaperAgent one-click offline CI quality gate")
    parser.add_argument("--fast", action="store_true", help="Skip full pytest suite (run fast static & invariant gates only)")
    parser.add_argument("--json", action="store_true", help="Output JSON report")
    args = parser.parse_args()

    t0 = time.perf_counter()
    results = run_gates(fast=args.fast)
    total_s = round(time.perf_counter() - t0, 2)
    ok = all(r.passed for r in results)

    if args.json:
        print(json.dumps(dict(passed=ok, total_seconds=total_s, gates=[asdict(r) for r in results]), ensure_ascii=False, indent=2))
    else:
        print("=== PaperAgent Offline CI Quality Gate ===")
        for r in results:
            tag = "PASS" if r.passed else "FAIL"
            print(f"[{tag}] {r.name:<30s} ({r.seconds:>5.2f}s)  {r.detail}")
        print(f"=== Result: {'ALL GATES PASSED' if ok else 'GATE FAILED'} ({total_s:.2f}s) ===")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
