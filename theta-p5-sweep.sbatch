#!/bin/bash
#SBATCH -J theta-p5-sweep
#SBATCH -p Teaching
#SBATCH -w landonia11
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH -c 2
#SBATCH --mem 40G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
#
# Two prompt-blind aesthetics on the neutral prompt, then the 2D latent explorer:
#   1. run_ttt.py --prompt-preset neutral --aesthetic A|B  for every space in SPACES
#      (theta first for both styles, so the Theta plane is ready even if raw has to resume)
#   2. sweep_2d.py over z(α, β) = z0 + α·Δz_A + β·Δz_B (+ raw twin) -> runs/$RUN_TAG-explorer/explorer.html
# Knobs (via ./deploy.sh sweep VAR=VALUE ...):
#   RUN_TAG=plane            runs/$RUN_TAG-<aesthetic>-<space>, runs/$RUN_TAG-explorer
#   AESTHETICS="sumie crt"   exactly two judge presets (style A, style B)
#   SPACES="theta raw"       raw adds the raw-LoRA comparison track
#   EXTRA_ARGS="--rounds 12" passed to every run_ttt.py
#   SWEEP_ARGS="--alphas 0:1.25:6 --betas 0:1.25:6"
#   SWEEP_RESERVE_MIN=20     walltime kept for the sweep (greedy generation of the grid + renders)
# Exit code 3 = time budget reached with state saved: resubmit the same command; finished runs are skipped
# and the explorer is rebuilt from whatever style pairs are complete.

set -uo pipefail
die() { echo "FATAL: $*" >&2; exit 1; }

PROJECT="${SLURM_SUBMIT_DIR:-$HOME/theta-p5}"
cd "$PROJECT" || die "no project dir $PROJECT"
mkdir -p logs runs

RUN_TAG="${RUN_TAG:-plane}"
AESTHETICS="${AESTHETICS:-sumie crt}"
SPACES="${SPACES:-theta raw}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
SWEEP_ARGS="${SWEEP_ARGS:-}"
SWEEP_RESERVE_MIN="${SWEEP_RESERVE_MIN:-20}"
STAGE_LOCAL="${STAGE_LOCAL:-1}"
read -r STYLE_A STYLE_B EXTRA_STYLE <<< "$AESTHETICS"
[ -n "${STYLE_B:-}" ] && [ -z "${EXTRA_STYLE:-}" ] || die "AESTHETICS must name exactly two presets (got '$AESTHETICS')"

export UV_PROJECT_ENVIRONMENT="$PROJECT/.venv"
export UV_CACHE_DIR="$PROJECT/.uv-cache"
export HF_HOME="${HF_HOME:-$PROJECT/hf}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="$HF_HUB_OFFLINE"
export HF_HUB_DISABLE_TELEMETRY=1
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-$PROJECT/.ms-playwright}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export TOKENIZERS_PARALLELISM=false
JOBTMP="${TMPDIR:-/tmp}/theta-p5-${SLURM_JOB_ID:-local}"
export TORCHINDUCTOR_CACHE_DIR="$JOBTMP/inductor" TRITON_CACHE_DIR="$JOBTMP/triton"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
trap 'rm -rf "$JOBTMP"' EXIT

echo "[$(date +%T)] job ${SLURM_JOB_ID:-?} on $(hostname) | styles: $STYLE_A × $STYLE_B | spaces: $SPACES | tag: $RUN_TAG"
nvidia-smi --query-gpu=name,memory.used,memory.total,driver_version --format=csv,noheader || true
command -v uv >/dev/null || export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || die "uv not found (run ./deploy.sh setup)"
[ -d "$HF_HOME/hub" ] || die "HF cache $HF_HOME/hub missing (run ./deploy.sh setup to prefetch on the login node)"

if [ "$STAGE_LOCAL" = "1" ] && [ -d /disk/scratch ] && [ -w /disk/scratch ]; then
  LOCAL_HF="/disk/scratch/$USER/theta-p5-hf"
  mkdir -p "$LOCAL_HF"
  echo "[$(date +%T)] staging HF cache -> $LOCAL_HF"
  if rsync -a --delete "$HF_HOME/hub/" "$LOCAL_HF/hub/"; then
    touch "$LOCAL_HF/STAGED" && export HF_HOME="$LOCAL_HF"
  else
    echo "staging failed; loading from $HF_HOME"
  fi
fi

RUN="uv run --frozen --no-dev python"
$RUN renderer.py --selftest || die "headless Chromium cannot render here (missing system libs?)"

START=$(date +%s)
WALLTIME_MIN="${WALLTIME_MIN:-240}"
DEADLINE=$(( START + WALLTIME_MIN*60 - 10*60 ))
EVOLVE_DEADLINE=$(( DEADLINE - SWEEP_RESERVE_MIN*60 ))

status=0
for space in $SPACES; do
  for style in "$STYLE_A" "$STYLE_B"; do
    left_min=$(( (EVOLVE_DEADLINE - $(date +%s)) / 60 ))
    if [ "$left_min" -le 5 ]; then echo "no evolution time left for $style/$space"; status=3; break 2; fi
    echo "[$(date +%T)] === $style · $space (budget ${left_min} min) ==="
    # shellcheck disable=SC2086
    $RUN run_ttt.py --space "$space" --aesthetic "$style" --prompt-preset neutral \
      --run-dir "runs/$RUN_TAG-$style-$space" --time-budget-min "$left_min" $EXTRA_ARGS
    rc=$?
    if [ $rc -eq 3 ]; then status=3; break 2; fi
    [ $rc -eq 0 ] || die "run_ttt.py $style/$space exited $rc"
  done
done

# The explorer uses every space whose two runs finished (adapter_final/ is written at the end of a run).
done_run() { [ -d "runs/$RUN_TAG-$1-$2/adapter_final" ]; }
sweep=()
if done_run "$STYLE_A" theta && done_run "$STYLE_B" theta; then
  sweep+=(--delta-a "runs/$RUN_TAG-$STYLE_A-theta" --delta-b "runs/$RUN_TAG-$STYLE_B-theta")
fi
if done_run "$STYLE_A" raw && done_run "$STYLE_B" raw; then
  sweep+=(--raw-a "runs/$RUN_TAG-$STYLE_A-raw" --raw-b "runs/$RUN_TAG-$STYLE_B-raw")
fi
if [ ${#sweep[@]} -gt 0 ]; then
  echo "[$(date +%T)] === 2D latent sweep: ${sweep[*]} ==="
  # shellcheck disable=SC2086
  $RUN sweep_2d.py "${sweep[@]}" --out "runs/$RUN_TAG-explorer" $SWEEP_ARGS || echo "sweep_2d.py failed (exit $?)"
else
  echo "no complete style pair yet; resubmit to continue evolving"
fi
echo "[$(date +%T)] done (status $status). Explorer: runs/$RUN_TAG-explorer/explorer.html"
exit $status
