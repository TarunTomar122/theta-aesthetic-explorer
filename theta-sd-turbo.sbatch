#!/bin/bash
#SBATCH -J theta-p5-sd
#SBATCH -p Teaching
#SBATCH -w landonia11
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH -c 2
#SBATCH --mem 40G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
#
# SD-Turbo + Theta weight-space aesthetic evolution, then the 2D explorer and zero-shot OOD transfer:
#   1. sd_theta_ttt.py --space theta --style A|B   (200 rounds x 16 candidates, CLIP judge)
#   2. sd_theta_ttt.py --space raw   --style A|B   (matched raw-LoRA control)
#   3. sd_sweep_2d.py -> runs/$RUN_TAG-explorer/{explorer.html, ood_grid.png, sd_grid.json}
# Knobs (./deploy.sh sd VAR=VALUE ...):
#   RUN_TAG=sd                 runs/$RUN_TAG-<style>-<space>, runs/$RUN_TAG-explorer
#   STYLES="indian japanese"   two or more of indian japanese moroccan dutch (pairs: consecutive)
#   SPACES="theta raw"         theta first for every style, so the Theta plane is ready even if raw must resume
#   ROUNDS=200                 ES rounds per run
#   EXTRA_ARGS="--lora-scope cross"   passed to every sd_theta_ttt.py
#   SWEEP_ARGS="--ood-raw"     passed to sd_sweep_2d.py
#   SWEEP_RESERVE_MIN=12       walltime kept for the sweep
# Exit code 3 = time budget hit with state saved: resubmit the same command; finished runs are skipped.
# Models must be in the HF cache first (login node): PREFETCH_ARGS="--sd --with-embedder" ./deploy.sh setup

set -uo pipefail
die() { echo "FATAL: $*" >&2; exit 1; }

PROJECT="${SLURM_SUBMIT_DIR:-$HOME/theta-p5}"
cd "$PROJECT" || die "no project dir $PROJECT"
mkdir -p logs runs

RUN_TAG="${RUN_TAG:-sd}"
STYLES="${STYLES:-indian japanese}"
SPACES="${SPACES:-theta raw}"
ROUNDS="${ROUNDS:-200}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
SWEEP_ARGS="${SWEEP_ARGS:-}"
SWEEP_RESERVE_MIN="${SWEEP_RESERVE_MIN:-12}"
STAGE_LOCAL="${STAGE_LOCAL:-1}"
read -r -a STYLE_LIST <<< "$STYLES"
[ ${#STYLE_LIST[@]} -ge 1 ] || die "STYLES is empty"  # the 2D sweep below still needs two finished styles

export UV_PROJECT_ENVIRONMENT="$PROJECT/.venv"
export UV_CACHE_DIR="$PROJECT/.uv-cache"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="$HF_HUB_OFFLINE"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export TOKENIZERS_PARALLELISM=false
JOBTMP="${TMPDIR:-/tmp}/theta-sd-${SLURM_JOB_ID:-local}"
export TORCHINDUCTOR_CACHE_DIR="$JOBTMP/inductor" TRITON_CACHE_DIR="$JOBTMP/triton"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
trap 'rm -rf "$JOBTMP"' EXIT

# HF cache: the node-local copy /disk/scratch/$USER/theta-p5-hf if present (topped up from the home cache,
# which is where the login-node prefetch puts new models), else ~/theta-p5/hf.
HOME_HF="${HF_HOME:-$PROJECT/hf}"
LOCAL_HF="/disk/scratch/$USER/theta-p5-hf"
export HF_HOME="$HOME_HF"
if [ "$STAGE_LOCAL" = "1" ] && [ -d /disk/scratch ] && [ -w /disk/scratch ]; then
  mkdir -p "$LOCAL_HF/hub"
  echo "[$(date +%T)] topping up node-local HF cache $LOCAL_HF from $HOME_HF"
  if [ -d "$HOME_HF/hub" ] && rsync -a "$HOME_HF/hub/" "$LOCAL_HF/hub/"; then touch "$LOCAL_HF/STAGED"; fi
fi
[ -d "$LOCAL_HF/hub" ] && [ -f "$LOCAL_HF/STAGED" ] && export HF_HOME="$LOCAL_HF"

echo "[$(date +%T)] job ${SLURM_JOB_ID:-?} on $(hostname) | styles: $STYLES | spaces: $SPACES | rounds: $ROUNDS | HF_HOME=$HF_HOME"
nvidia-smi --query-gpu=name,memory.used,memory.total,driver_version --format=csv,noheader || true
command -v uv >/dev/null || export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || die "uv not found (run ./deploy.sh setup)"
for repo in models--stabilityai--sd-turbo models--openai--clip-vit-large-patch14 models--weightspacelabs--theta-200M; do
  [ -d "$HF_HOME/hub/$repo" ] || die "$repo missing from $HF_HOME/hub (PREFETCH_ARGS=\"--sd --with-embedder\" ./deploy.sh setup)"
done
if [ ! -d "$HF_HOME/hub/models--Qwen--Qwen3-Embedding-8B" ] && [ -z "$(ls runs/.lape_cache 2>/dev/null)" ]; then
  echo "WARNING: no Qwen3-Embedding-8B and no runs/.lape_cache: UNet LoRA keys may have no LAPE vectors"
fi

RUN="uv run --frozen --no-dev python"
START=$(date +%s)
WALLTIME_MIN="${WALLTIME_MIN:-120}"
DEADLINE=$(( START + WALLTIME_MIN*60 - 5*60 ))
EVOLVE_DEADLINE=$(( DEADLINE - SWEEP_RESERVE_MIN*60 ))

status=0
for space in $SPACES; do
  for style in "${STYLE_LIST[@]}"; do
    left_min=$(( (EVOLVE_DEADLINE - $(date +%s)) / 60 ))
    if [ "$left_min" -le 3 ]; then echo "no evolution time left for $style/$space"; status=3; break 2; fi
    echo "[$(date +%T)] === $style · $space (budget ${left_min} min) ==="
    # shellcheck disable=SC2086
    $RUN sd_theta_ttt.py --space "$space" --style "$style" --rounds "$ROUNDS" \
      --run-dir "runs/$RUN_TAG-$style-$space" --time-budget-min "$left_min" $EXTRA_ARGS
    rc=$?
    if [ $rc -eq 3 ]; then status=3; break 2; fi
    [ $rc -eq 0 ] || die "sd_theta_ttt.py $style/$space exited $rc"
  done
done

# Sweep every space in which at least two styles finished (best.png is written at the end of a run).
done_run() { [ -f "runs/$RUN_TAG-$1-$2/best.png" ]; }
theta=(); raw=()
for style in "${STYLE_LIST[@]}"; do
  done_run "$style" theta && theta+=("$style=runs/$RUN_TAG-$style-theta")
  done_run "$style" raw && raw+=("$style=runs/$RUN_TAG-$style-raw")
done
sweep=()
[ ${#theta[@]} -ge 2 ] && sweep+=(--runs "${theta[@]}")
[ ${#raw[@]} -ge 2 ] && sweep+=(--raw-runs "${raw[@]}")
if [ ${#sweep[@]} -gt 0 ]; then
  echo "[$(date +%T)] === 2D sweep + OOD transfer: ${sweep[*]} ==="
  # shellcheck disable=SC2086
  $RUN sd_sweep_2d.py "${sweep[@]}" --out "runs/$RUN_TAG-explorer" $SWEEP_ARGS || echo "sd_sweep_2d.py failed (exit $?)"
else
  echo "no complete style pair yet; resubmit to continue evolving"
fi
echo "[$(date +%T)] done (status $status). Explorer: runs/$RUN_TAG-explorer/explorer.html  OOD: runs/$RUN_TAG-explorer/ood_grid.png"
exit $status
