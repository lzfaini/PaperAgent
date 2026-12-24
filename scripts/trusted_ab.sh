#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
export NANOCC_CORPUS_DIR="$HOME/PaperAgent/corpus" NANOCC_MODEL_CACHE_DIR="$HOME/PaperAgent/.cache/models"
export PAPERAGENT_TRACE=1 PAPERAGENT_HARNESS=1
export PAPERAGENT_ATOMIC=1 PAPERAGENT_NLI=guard
exec "$HOME/PaperAgent/.venvs/paperagent/bin/python" -c '
from pathlib import Path
from local_env import load_local_env
load_local_env(Path.home()/"PaperAgent"/".env")
from eval.harness_ab import main
main()
' --trusted-ab --output benchmarks/trusted-v4 "$@"
