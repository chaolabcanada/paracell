#!/usr/bin/env bash
# Generic multi-GPU Slurm array template for Paracell.
# Runs one Paracell shard process per GPU with node-local staging.
#
# Single node (e.g., 4 GPUs = 4 shards):
#   PARACELL_CONFIG=config.yaml IMAGE_SRC=/path/to/images RESULT_DIR=/path/to/out \
#     sbatch --account=<YOUR_SLURM_ACCOUNT> slurm/paracell_gpu_array.sbatch
#
# Multi-node array (e.g., 4 nodes x 4 GPUs = 16 shards):
#   ARRAY_SIZE=4 PARACELL_CONFIG=config.yaml IMAGE_SRC=/path/to/images RESULT_DIR=/path/to/out \
#     sbatch --account=<YOUR_SLURM_ACCOUNT> --array=0-3 slurm/paracell_gpu_array.sbatch
#
# See docs/hpc_slurm.rst for merge instructions and tuning options.
#SBATCH --job-name=paracell
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail

GPUS_PER_NODE="${GPUS_PER_NODE:-4}"
ARRAY_ID="${SLURM_ARRAY_TASK_ID:-0}"
ARRAY_SIZE="${ARRAY_SIZE:-${SLURM_ARRAY_TASK_COUNT:-1}}"
NUM_SHARDS=$(( ARRAY_SIZE * GPUS_PER_NODE ))

: "${PARACELL_CONFIG:?Set PARACELL_CONFIG to the analysis YAML path}"
: "${IMAGE_SRC:?Set IMAGE_SRC to the raw image directory}"
: "${RESULT_DIR:?Set RESULT_DIR to the shared output directory}"
REPO_DIR="${REPO_DIR:-$SLURM_SUBMIT_DIR}"
CPUS_PER_SHARD=$(( ${SLURM_CPUS_PER_TASK:-16} / GPUS_PER_NODE ))

# ---- node-local scratch staging ---------------------------------------------
LOCAL="${SLURM_TMPDIR:-${TMPDIR:-/tmp}/paracell_${SLURM_JOB_ID:-$$}}"
LOCAL_IMAGES="$LOCAL/images"
LOCAL_OUT="$LOCAL/out"
mkdir -p "$LOCAL_IMAGES" "$LOCAL_OUT" "$RESULT_DIR"
echo "[$(date +%T)] Staging $IMAGE_SRC -> $LOCAL_IMAGES"
rsync -a --info=stats1 "$IMAGE_SRC"/ "$LOCAL_IMAGES"/

# ---- cache routing (keep model weights off home quotas) ---------------------
export TMPDIR="$LOCAL/tmp"
mkdir -p "$TMPDIR"
export TORCH_HOME="${TORCH_HOME:-$LOCAL/cache/torch}"
export HF_HOME="${HF_HOME:-$LOCAL/cache/hf}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$LOCAL/cache/xdg}"
mkdir -p "$TORCH_HOME" "$HF_HOME" "$XDG_CACHE_HOME"

# ---- thread and CUDA configuration ------------------------------------------
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

if [[ -n "${PARACELL_VENV:-}" && -f "${PARACELL_VENV}/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "${PARACELL_VENV}/bin/activate"
fi

# ---- launch one shard per GPU -----------------------------------------------
cd "$REPO_DIR"
pids=()
for g in $(seq 0 $(( GPUS_PER_NODE - 1 ))); do
    shard=$(( ARRAY_ID * GPUS_PER_NODE + g ))
    out="$LOCAL_OUT/shard_$shard"
    mkdir -p "$out"
    cfg="$out/run_config.yaml"
    python - "$PARACELL_CONFIG" "$cfg" "$LOCAL_IMAGES" "$out" "$CPUS_PER_SHARD" <<'PY'
import sys, yaml
src, dst, images, out, workers = sys.argv[1:6]
with open(src) as fh:
    cfg = yaml.safe_load(fh)
cfg["image_dir"] = images
cfg["output_dir"] = out
cfg["n_workers"] = max(1, int(workers) - 1)
cfg["quality_control"] = True
with open(dst, "w") as fh:
    yaml.safe_dump(cfg, fh, sort_keys=False)
PY
    echo "[$(date +%T)] Launching shard $shard/$NUM_SHARDS on GPU $g"
    CUDA_VISIBLE_DEVICES=$g paracell analyze "$cfg" \
        --shard-idx "$shard" --num-shards "$NUM_SHARDS" \
        > "$out/stdout.log" 2>&1 &
    pids+=($!)
done

rc=0
for pid in "${pids[@]}"; do
    wait "$pid" || rc=$?
done

# ---- copy shard outputs back to shared storage ------------------------------
for g in $(seq 0 $(( GPUS_PER_NODE - 1 ))); do
    shard=$(( ARRAY_ID * GPUS_PER_NODE + g ))
    mkdir -p "$RESULT_DIR/shard_$shard"
    rsync -a --exclude 'run_config.yaml' "$LOCAL_OUT/shard_$shard"/ "$RESULT_DIR/shard_$shard"/
done

echo "[$(date +%T)] Finished with rc=$rc. After all array tasks complete, merge with:"
echo "  python slurm/merge_shards.py --shard-dir $RESULT_DIR --out-dir $RESULT_DIR/merged --num-shards $NUM_SHARDS"
exit $rc
