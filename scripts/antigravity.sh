#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
src="$PWD"
base="$HOME/PaperAgent"
py="$base/.venvs/paperagent/bin/python"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
export PAPERAGENT_WINDOWS_OLLAMA=1
if [[ "${1:-}" == v3-metrics ]]; then
  exec "$py" -m eval.multi_metrics
fi
if [[ "${1:-}" == reader-scope ]]; then
  export PAPERAGENT_NLI=guard PAPERAGENT_TRACE=0
  exec "$py" -m eval.reader_scope
fi
if [[ "${1:-}" == replay-reflect ]]; then
  exec "$py" -m eval.reflect_replay
fi
if [[ "${1:-}" == ablate ]]; then
  export PAPERAGENT_NLI=guard PAPERAGENT_TRACE=0
  exec "$py" -m eval.multi_ablation "${@:2}"
fi
if [[ "${1:-}" == v3 ]]; then
  exec "$py" -m eval.multi_v3 "${@:2}"
fi
if [[ "${1:-}" == research-ab ]]; then
  exec "$py" -m eval.research_ab "${@:2}"
fi
if [[ "${1:-}" == research ]]; then
  export PAPERAGENT_NLI=guard
  exec "$py" -m eval.research_demo "${@:2}"
fi
if [[ "${1:-}" == faults ]]; then
  exec "$py" -m eval.fault_injection
fi
if [[ "${1:-}" == scoped ]]; then
  export PAPERAGENT_RETRIEVAL=scoped
fi
if [[ "${1:-}" == eval-scoped ]]; then
  exec "$py" -m eval.scoped_paired
fi
if [[ "${1:-}" == budget ]]; then
  export PAPERAGENT_RETRIEVAL=budget
fi
if [[ "${1:-}" == eval-budget ]]; then
  exec "$py" -m eval.v3_paired
fi
if [[ "${1:-}" == adaptive ]]; then
  export PAPERAGENT_RETRIEVAL=adaptive
fi
if [[ "${1:-}" == eval-adaptive ]]; then
  exec "$py" -m eval.adaptive_run
fi
if [[ "${1:-}" == route ]]; then
  export PAPERAGENT_RETRIEVAL=route
fi
if [[ "${1:-}" == probe-hyde ]]; then
  exec "$py" -c 'from retrieval.hypothesis import generate; print(generate("Self-RAG 的核心贡献是什么？"))'
fi
if [[ ! -x "$py" ]]; then echo "Missing local WSL runtime. See START_HERE.md"; exit 1; fi
if [[ "${1:-}" == advanced ]]; then
  exec "$py" -m eval.advanced_run
fi
if [[ "${1:-}" == nli ]]; then
  exec "$py" -m eval.nli_probe
fi
if [[ "${1:-}" == atomic ]]; then
  exec "$py" -m eval.atomic_probe
fi
if [[ "${1:-}" == v5 ]]; then
  exec "$py" -m eval.v5_report
fi
if [[ "${1:-}" == ci ]]; then
  export PAPERAGENT_TRACE=0
  if [[ ! -e corpus/chunks.jsonl && -f "$base/corpus/chunks.jsonl" ]]; then
    cp --no-clobber "$base/corpus/chunks.jsonl" corpus/chunks.jsonl
  fi
  exec "$py" scripts/ci_gate.py "${@:2}"
fi
if [[ "${1:-}" == test ]]; then
  export PAPERAGENT_TRACE=0
  if [[ ! -e corpus/chunks.jsonl && -f "$base/corpus/chunks.jsonl" ]]; then
    cp --no-clobber "$base/corpus/chunks.jsonl" corpus/chunks.jsonl
  fi
  exec "$py" -m pytest -q -p no:cacheprovider
fi
umask 077
mkdir -p "$HOME/antigravity-runtime"
cd "$HOME/antigravity-runtime"
export PYTHONPATH="$src" NANOCC_MODEL_CACHE_DIR="$base/.cache/models" NANOCC_CORPUS_DIR="$base/corpus"
export PAPERAGENT_TRACE=1 PAPERAGENT_HARNESS=1
export PAPERAGENT_RESILIENCE="${PAPERAGENT_RESILIENCE:-1}"
export PAPERAGENT_TRUSTED_RAG="${PAPERAGENT_TRUSTED_RAG:-1}"
export PAPERAGENT_NLI="${PAPERAGENT_NLI:-guard}"
export PAPERAGENT_CONTEXT_V1="${PAPERAGENT_CONTEXT_V1:-1}"
exec "$py" -c '
import runpy,sys
from pathlib import Path
from local_env import load_local_env
import pipeline.evidence_loop as loop
assert Path(loop.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve())
print("Source:",loop.__file__,flush=True)
load_local_env(Path.home()/"PaperAgent"/".env")
sys.argv=["web","--model","qwen/qwen3.8-max","--port","8012"]
runpy.run_module("web",run_name="__main__")
' "$src"
