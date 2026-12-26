#!/usr/bin/env bash
# Launch an ORPick evaluation command inside an isolated 8-vCPU / 8-GiB cgroup container.
set -euo pipefail

IMAGE="${ORPICK_IMAGE:-orpick-runtime:latest}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <python_script_and_args...>"
  echo "Example: $0 scripts/evaluate_non_llm.py --policy default_exact --membership /workspace/data/eval_120/MEMBERSHIP.json --q-reference /workspace/data/eval_120/Q_REFERENCE.json --output-dir /workspace/runs/smoke --limit 1"
  exit 1
fi

exec docker run --rm \
  --cpus=8 \
  --memory=8g \
  --memory-swap=8g \
  --add-host=host.docker.internal:host-gateway \
  -v "${REPO_ROOT}:/workspace" \
  -w /workspace \
  "${IMAGE}" "$@"
