#!/bin/bash
#SBATCH -J theta-p5-ttt
#SBATCH -p Teaching
#SBATCH -w landonia11
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH -c 2
#SBATCH --mem 40G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
#
# Zero-backprop test-time latent evolution (Theta) for p5.js art on one A6000.
# Submit from the project root (deploy.sh does this). Knobs, all optional, via --export=ALL,VAR=...:
#   SPACES="theta raw best_of_n"   spaces to run, sequentially, each in runs/$RUN_TAG-<space>
#   RUN_TAG=main                    stable tag => resubmitting the same job resumes every run
#   EXTRA_ARGS="--rounds 12 ..."    passed to run_ttt.py for every space
#   HF_HUB_OFFLINE=1                compute nodes run offline (prefetch on the login node first)
#   STAGE_LOCAL=1                   copy the HF cache to node-local /disk/scratch once (fast loads)
# Exit code 3 = time budget reached with state saved: resubmit the same command to continue.

set -uo pipefail
die() { echo "FATAL: $*" >&2; exit 1; }

PROJECT="${SLURM_SUBMIT_DIR:-$HOME/theta-p5}"
cd "$PROJECT" || die "no project dir $PROJECT"
mkdir -p logs runs

SPACES="${SPACES:-theta raw best_of_n}"
RUN_TAG="${RUN_TAG:-main}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
STAGE_LOCAL="${STAGE_LOCAL:-1}"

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

echo "[$(date +%T)] job ${SLURM_JOB_ID:-?} on $(hostname) | spaces: $SPACES | tag: $RUN_TAG | extra: $EXTRA_ARGS"
nvidia-smi --query-gpu=name,memory.used,memory.total,driver_version --format=csv,noheader || true
command -v uv >/dev/null || export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || die "uv not found (run ./deploy.sh setup)"
[ -d "$HF_HOME/hub" ] || die "HF cache $HF_HOME/hub missing (run ./deploy.sh setup to prefetch on the login node)"

# /home reads at ~30 MB/s: stage the HF cache to node-local scratch once (rsync is incremental).
if [ "$STAGE_LOCAL" = "1" ] && [ -d /disk/scratch ] && [ -w /disk/scratch ]; then
  LOCAL_HF="/disk/scratch/$USER/theta-p5-hf"
  mkdir -p "$LOCAL_HF"
  echo "[$(date +%T)] staging HF cache -> $LOCAL_HF"
  if rsync -a --delete "$HF_HOME/hub/" "$LOCAL_HF/hub/"; then
    touch "$LOCAL_HF/STAGED" && export HF_HOME="$LOCAL_HF"
  else
    echo "staging failed; loading from $HF_HOME"
  fi
  echo "[$(date +%T)] HF_HOME=$HF_HOME"
fi

RUN="uv run --frozen --no-dev python"
$RUN renderer.py --selftest || die "headless Chromium cannot render here (missing system libs?)"

START=$(date +%s)
WALLTIME_MIN="${WALLTIME_MIN:-240}"        # keep in sync with -t if you change it
DEADLINE=$(( START + WALLTIME_MIN*60 - 15*60 ))   # keep 15 min for model loads/report/adapter writing

status=0
for space in $SPACES; do
  left_min=$(( (DEADLINE - $(date +%s)) / 60 ))
  if [ "$left_min" -le 5 ]; then echo "no time left for $space"; status=3; break; fi
  echo "[$(date +%T)] === $space (budget ${left_min} min) ==="
  # shellcheck disable=SC2086
  $RUN run_ttt.py --space "$space" --run-dir "runs/$RUN_TAG-$space" --time-budget-min "$left_min" $EXTRA_ARGS
  rc=$?
  if [ $rc -eq 3 ]; then status=3; break; fi
  [ $rc -eq 0 ] || die "run_ttt.py --space $space exited $rc"
done

runs=$(ls -d runs/"$RUN_TAG"-theta runs/"$RUN_TAG"-raw runs/"$RUN_TAG"-best_of_n 2>/dev/null | tr '\n' ' ')
[ -n "$runs" ] && $RUN compare_runs.py $runs --out "runs/$RUN_TAG-compare" || true
echo "[$(date +%T)] done (status $status). Results under runs/$RUN_TAG-*"
exit $status
