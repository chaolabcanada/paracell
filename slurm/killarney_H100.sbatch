#!/usr/bin/env bash
# Paracell on PAICE Killarney: H100 80GB nodes. One shard process per GPU, BF16/TF32 tuning.
#
# Single node:      sbatch slurm/killarney_H100.sbatch
# Many nodes:       sbatch --array=0-7 slurm/vulcan_4xL40S.sbatch      (8 nodes x 4 H100 = 32 shards)
#
# Required env (export before sbatch, or edit the defaults below):
#   PARACELL_CONFIG   analysis YAML (same format as `paracell analyze`)
#   IMAGE_SRC         raw image directory on shared storage (staged to node-local NVMe)
#   RESULT_DIR        shared output directory (shard parquets are copied back here)
# See docs/HPC_SLURM.md.
#SBATCH --job-name=paracell-killarney
#SBATCH --account=aip-zeraatd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:4
#SBATCH --cpus-per-task=48
#SBATCH --mem=400G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail

GPUS_PER_NODE=4
ARRAY_ID="${SLURM_ARRAY_TASK_ID:-0}"
ARRAY_SIZE="${ARRAY_SIZE:-${SLURM_ARRAY_TASK_COUNT:-1}}"
NUM_SHARDS=$(( ARRAY_SIZE * GPUS_PER_NODE ))

: "${PARACELL_CONFIG:?set PARACELL_CONFIG to the analysis yaml}"
: "${IMAGE_SRC:?set IMAGE_SRC to the raw image directory}"
: "${RESULT_DIR:?set RESULT_DIR to the shared output directory}"
REPO_DIR="${REPO_DIR:-$SLURM_SUBMIT_DIR}"
VENV="${PARACELL_VENV:-$HOME/envs/paracell}"
CPUS_PER_SHARD=$(( SLURM_CPUS_PER_TASK / GPUS_PER_NODE ))

# ---- node-local NVMe staging ------------------------------------------------
LOCAL="${SLURM_TMPDIR:?SLURM_TMPDIR is not set (not inside a Slurm job?)}"
LOCAL_IMAGES="$LOCAL/images"
LOCAL_OUT="$LOCAL/out"
mkdir -p "$LOCAL_IMAGES" "$LOCAL_OUT" "$RESULT_DIR"
echo "[$(date +%T)] staging $IMAGE_SRC -> $LOCAL_IMAGES"
rsync -a --info=stats1 "$IMAGE_SRC"/ "$LOCAL_IMAGES"/

# ---- cache routing (keep model weights and temp files off $HOME quota) ------
export TMPDIR="$LOCAL/tmp"; mkdir -p "$TMPDIR"
export TORCH_HOME="${TORCH_HOME:-${SCRATCH:-$LOCAL}/cache/torch}"
export HF_HOME="${HF_HOME:-${SCRATCH:-$LOCAL}/cache/hf}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${SCRATCH:-$LOCAL}/cache/xdg}"
export CELLPOSE_LOCAL_MODELS_PATH="${CELLPOSE_LOCAL_MODELS_PATH:-$HOME/.cellpose/models}"
mkdir -p "$TORCH_HOME" "$HF_HOME" "$XDG_CACHE_HOME"

# ---- thread / CUDA settings -------------------------------------------------
export OMP_NUM_THREADS=1          # CPU parallelism comes from n_workers processes, not BLAS threads
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
# H100 tuning: allow TF32 for fp32 cuBLAS matmuls. BF16 autocast for the DINOv2 backbones is
# already auto-selected on Hopper by paracell.feature_extraction.dfe (_select_autocast_dtype).
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1
export NVIDIA_TF32_OVERRIDE=1

module load python/3.11 cuda 2>/dev/null || true
# shellcheck disable=SC1091
source "$VENV/bin/activate"

# ---- per-shard configs (image_dir/output_dir rewritten to node-local paths) ----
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
cfg = yaml.safe_load(open(src))
cfg["image_dir"], cfg["output_dir"] = images, out
cfg["n_workers"] = max(1, int(workers) - 1)
cfg["quality_control"] = True          # writes shard_{i}_of_{n}_all_cells.parquet
yaml.safe_dump(cfg, open(dst, "w"), sort_keys=False)
PY
    echo "[$(date +%T)] shard $shard/$NUM_SHARDS -> GPU $g"
    CUDA_VISIBLE_DEVICES=$g paracell analyze "$cfg" \
        --shard-idx "$shard" --num-shards "$NUM_SHARDS" \
        > "$out/stdout.log" 2>&1 &
    pids+=($!)
done

rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done

# ---- copy shard outputs back to shared storage (even on failure, for debugging) ----
for g in $(seq 0 $(( GPUS_PER_NODE - 1 ))); do
    shard=$(( ARRAY_ID * GPUS_PER_NODE + g ))
    mkdir -p "$RESULT_DIR/shard_$shard"
    rsync -a --exclude 'run_config.yaml' "$LOCAL_OUT/shard_$shard"/ "$RESULT_DIR/shard_$shard"/
done
echo "[$(date +%T)] done rc=$rc; once all array tasks finish run:"
echo "  python slurm/merge_shards.py --shard-dir $RESULT_DIR --out-dir $RESULT_DIR/merged --num-shards $NUM_SHARDS"
exit $rc
