#!/usr/bin/env bash
# Batched rsync + setup/submit/status for the Edinburgh mlp cluster (landonia11).
# Every subcommand makes at most one rsync + one ssh session (cluster rule: <= 3 ssh per 5 min),
# and a local guard refuses to exceed that. Requires VPN + a Kerberos ticket (see HALO runbook).
#
#   ./deploy.sh sync                         push code to $REMOTE:$REMOTE_DIR
#   ./deploy.sh setup                        sync + uv sync + Chromium + prefetch models on the login node
#   ./deploy.sh submit [VAR=VALUE ...]       sync + sbatch (vars: SPACES RUN_TAG EXTRA_ARGS STAGE_LOCAL WALLTIME_MIN)
#   ./deploy.sh sweep [VAR=VALUE ...]        sync + sbatch theta-p5-sweep.sbatch: two prompt-blind styles -> 2D explorer
#                                            (vars: RUN_TAG AESTHETICS SPACES EXTRA_ARGS SWEEP_ARGS SWEEP_RESERVE_MIN)
#   ./deploy.sh sd [VAR=VALUE ...]           sync + sbatch theta-sd-turbo.sbatch: SD-Turbo Theta evolution -> runs/sd-explorer
#                                            (vars: RUN_TAG STYLES SPACES ROUNDS EXTRA_ARGS SWEEP_ARGS; needs
#                                            PREFETCH_ARGS="--sd --with-embedder" ./deploy.sh setup once)
#   ./deploy.sh status [RUN_TAG]             queue, log tail and journal tail
#   ./deploy.sh fetch [RUN_TAG]              pull runs/<RUN_TAG>-* back to ./runs
#   ./deploy.sh demo                         local CPU dry run -> runs/dryrun-explorer/explorer.html (no ssh)
#
# Example:
#   ./deploy.sh setup
#   ./deploy.sh submit SPACES="theta raw best_of_n" RUN_TAG=wildflower1 EXTRA_ARGS="--rounds 12 --pairs 8"
#   ./deploy.sh sweep RUN_TAG=plane1 AESTHETICS="sumie crt"   # then: ./deploy.sh fetch plane1
set -euo pipefail

REMOTE="${REMOTE:-mlp}"
REMOTE_DIR="${REMOTE_DIR:-theta-p5}"            # relative to the remote $HOME
PREFETCH_ARGS="${PREFETCH_ARGS:---theta theta-200M}"
HERE="$(cd "$(dirname "$0")" && pwd)"
GUARD="${XDG_CACHE_HOME:-$HOME/.cache}/theta-p5-ssh.log"

guard() {  # $1 = number of ssh sessions about to be opened
  mkdir -p "$(dirname "$GUARD")"; touch "$GUARD"
  local now recent; now=$(date +%s)
  recent=$(awk -v n="$now" '$1 > n - 300' "$GUARD" | wc -l | tr -d ' ')
  if [ $((recent + $1)) -gt 3 ]; then
    echo "refusing: $recent ssh sessions in the last 5 min (limit 3). Try again shortly." >&2; exit 2
  fi
  for _ in $(seq "$1"); do echo "$now" >> "$GUARD"; done
}

sync_code() {
  rsync -az --timeout=60 --delete \
    --exclude '.venv/' --exclude 'runs/' --exclude 'logs/' --exclude 'hf/' --exclude '.uv-cache/' \
    --exclude '.ms-playwright/' --exclude '__pycache__/' --exclude '.pytest_cache/' --exclude '.git/' \
    --exclude 'x-teaser/' \
    --rsync-path="mkdir -p ~/$REMOTE_DIR && rsync" \
    "$HERE/" "$REMOTE:$REMOTE_DIR/"
}

remote() {  # run a script on the login node in one ssh session
  ssh -o BatchMode=yes "$REMOTE" "bash -s" <<EOF
set -euo pipefail
cd ~/$REMOTE_DIR
export PATH="\$HOME/.local/bin:\$PATH"
export UV_PROJECT_ENVIRONMENT=\$PWD/.venv UV_CACHE_DIR=\$PWD/.uv-cache HF_HOME=\$PWD/hf PLAYWRIGHT_BROWSERS_PATH=\$PWD/.ms-playwright
$1
EOF
}

cmd="${1:-}"; shift || true
case "$cmd" in
  sync)
    guard 1; sync_code; echo "synced to $REMOTE:~/$REMOTE_DIR" ;;
  setup)
    [ -s "$HERE/assets/p5-1.11.10.min.js" ] || (cd "$HERE" && P5_ALLOW_DOWNLOAD=1 uv run python renderer.py --fetch)
    guard 2; sync_code
    remote "
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --frozen --no-dev
uv run --frozen --no-dev playwright install chromium
uv run --frozen --no-dev python prefetch.py $PREFETCH_ARGS
uv run --frozen --no-dev python renderer.py --selftest || echo 'NOTE: Chromium self-test failed on the login node; the job re-checks on landonia11'
du -sh hf 2>/dev/null || true" ;;
  submit)
    exports="ALL"
    for kv in "$@"; do exports="$exports,$kv"; done
    guard 2; sync_code
    remote "mkdir -p logs && sbatch --export='$exports' theta-p5-ttt.sbatch && squeue -u \$USER -h -o '%.10i %.20j %.8T %.10M %.16R' | grep theta-p5 || true" ;;
  sweep)
    exports="ALL"
    for kv in "$@"; do exports="$exports,$kv"; done
    guard 2; sync_code
    remote "mkdir -p logs && sbatch --export='$exports' theta-p5-sweep.sbatch && squeue -u \$USER -h -o '%.10i %.20j %.8T %.10M %.16R' | grep theta-p5 || true" ;;
  sd)
    exports="ALL"
    for kv in "$@"; do exports="$exports,$kv"; done
    guard 2; sync_code
    remote "mkdir -p logs && sbatch --export='$exports' theta-sd-turbo.sbatch && squeue -u \$USER -h -o '%.10i %.20j %.8T %.10M %.16R' | grep theta-p5 || true" ;;
  demo)
    cd "$HERE" && uv run python sweep_2d.py --dry-run --out runs/dryrun-explorer "$@" ;;
  status)
    tag="${1:-main}"
    guard 1
    remote "
squeue -u \$USER -h -o '%.10i %.20j %.8T %.10M %.16R' | grep theta-p5 || echo 'no theta-p5 jobs queued'
log=\$(ls -t logs/theta-p5-*.out 2>/dev/null | head -1); [ -n \"\$log\" ] && { echo \"== \$log\"; tail -n 25 \"\$log\"; }
for j in runs/$tag-*/journal.jsonl; do [ -f \"\$j\" ] && { echo \"== \$j\"; tail -n 3 \"\$j\" | cut -c1-240; }; done; true" ;;
  fetch)
    tag="${1:-main}"
    guard 1; mkdir -p "$HERE/runs"
    rsync -az --timeout=60 --include "$tag-*/***" --exclude '*' "$REMOTE:$REMOTE_DIR/runs/" "$HERE/runs/"
    echo "fetched runs/$tag-* (open runs/$tag-theta/report.html, runs/$tag-compare/comparison.html, runs/$tag-explorer/explorer.html)" ;;
  *)
    sed -n '2,21p' "$0"; exit 1 ;;
esac
