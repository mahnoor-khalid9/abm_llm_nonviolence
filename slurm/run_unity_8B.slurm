#!/bin/bash
# =============================================================================
# run_unity_8B.slurm — NV Resistance Simulation on Unity with an ~8B model (Llama 3.1 8B, Qwen3 8B, Ministral 8B; 48 GB GPU)
#
# Architecture:
#   1. Start a vLLM server for $MODEL_NAME in the background
#   2. Wait for server to be healthy
#   3. Run N simulation runs in parallel workers (each in its own log directory)
#   4. Kill vLLM server on exit
#
# Submit:
#   bash slurm/submit.sh slurm/run_unity_8B.slurm   (adds e-mail alerts if NOTIFY_EMAIL is set in .env)
#
# Monitor:
#   squeue -u "$USER"
#   tail -f logs/sim_<jobid>.out
#
# Resume from run K if interrupted:
#   START_RUN=K N_RUNS=<remaining> bash slurm/submit.sh slurm/run_unity_8B.slurm
#   (run_cluster.py refuses to write over existing runs)
# =============================================================================


#SBATCH --job-name=nv_resistance_8B
#SBATCH --partition=gpu-highvram   # 48/80 GB GPUs (Unity, Dec 2026)
#SBATCH --nodes=1                  
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --constraint=vram48&sm_80   # >=48 GB and bf16-capable (A40/A100/L40S); older GPUs fall back to fp16
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=logs/sim_%j.out
#SBATCH --error=logs/sim_%j.err


# =============================================================================
# CONFIGURATION
# =============================================================================

# Each value can be overridden at submission, e.g.
#   MODEL_NAME=Qwen3-8B PROMPT_TYPE=CoT bash slurm/submit.sh slurm/run_unity_8B.slurm
N_RUNS="${N_RUNS:-100}"
PARALLEL_RUNS="${PARALLEL_RUNS:-25}"
GPU_BATCH_SIZE="${GPU_BATCH_SIZE:-25}"
START_RUN="${START_RUN:-1}"
# Port: unique per job so two jobs on one node never share a server
VLLM_PORT="${VLLM_PORT:-$((8000 + ${SLURM_JOB_ID:-0} % 1000))}"
MAX_WAIT="${MAX_WAIT:-600}"
PROMPT_TYPE="${PROMPT_TYPE:-ZeroShot}"     # ZeroShot | CoT
MAX_STEPS="${MAX_STEPS:-200}"
ENABLE_THINKING="${ENABLE_THINKING:-}"      # set to 1 to turn Qwen3 thinking on (off in reported runs)

# ── Paths ─────────────────────────────────────────────────────────────────────
# Machine-specific paths come from .env (WORK_DIR, VENV_PATH); see .env.example.
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_DIR/slurm/load_env.sh" || exit 1
: "${WORK_DIR:?Set WORK_DIR in .env (directory holding models/ and SimulationLogs/)}"
: "${VENV_PATH:?Set VENV_PATH in .env (Python virtual environment)}"
MODEL_CACHE="${HF_HOME:-${WORK_DIR}/huggingface_cache}"

SERVED_MODEL_NAME="${MODEL_NAME:-Llama-3.1-8B-Instruct}"   # folder name under $WORK_DIR/models
MODEL_PATH="${MODEL_PATH:-${WORK_DIR}/models/${SERVED_MODEL_NAME}}"
OUTPUT_DIR="${OUTPUT_DIR:-${WORK_DIR}/SimulationLogs/${SERVED_MODEL_NAME}_${PROMPT_TYPE}}"


# =============================================================================
# ENVIRONMENT SETUP
# =============================================================================

echo "=========================================="
echo "  Non-Violent Resistance Simulation"
echo "  Job ID:  $SLURM_JOB_ID"
echo "  Node:    $(hostname)"
echo "  Started: $(date)"
echo "  Runs:    $START_RUN → $((START_RUN + N_RUNS - 1))"
echo "=========================================="

module purge
module use /modules/uri_modulefiles
# No GCC module: compiler/GCC/12.3.0 fails to load on the GPU nodes
# (missing binutils dependency). The system GCC is used; on sm_80+ GPUs
# vLLM uses prebuilt FlashAttention kernels, so nothing is compiled.
module load python/3.11.7
module load cuda/12.1

# It helps to explicitly point to the compilers
export CC=$(which gcc)
export CXX=$(which g++)

# Python was compiled with GCC 13 — force NVCC to accept it
export NVCC_ALLOW_UNSUPPORTED_COMPILER=1


echo "=== Module Check ==="
which gcc
gcc --version
which nvcc
nvcc --version
echo "=== End Module Check ==="


source "${VENV_PATH}/bin/activate"
echo "Python: $(which python) — $(python --version)"

echo "--- GPU DIAGNOSTICS ---"
nvidia-smi
echo ""

python -c "
import torch, sys
print(f'Torch: {torch.__version__}  CUDA: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'Device: {torch.cuda.get_device_name(0)}')
"

export HF_HOME="${MODEL_CACHE}"
export TRANSFORMERS_CACHE="${MODEL_CACHE}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn

mkdir -p logs
mkdir -p "${OUTPUT_DIR}"

cd "$PROJECT_DIR"

# =============================================================================
# START vLLM SERVER
# =============================================================================

echo "[$(date +%H:%M:%S)] Starting vLLM server on port ${VLLM_PORT}..."

# Check port is free
# Move to the next free port if this one is taken
for _try in $(seq 1 50); do
    python -c "import socket,sys; s=socket.socket(); s.bind(('127.0.0.1', int(sys.argv[1])))" "$VLLM_PORT" 2>/dev/null && break
    echo "  Port ${VLLM_PORT} in use, trying $((VLLM_PORT + 1))"
    VLLM_PORT=$((VLLM_PORT + 1))
done

export VLLM_USE_V1=0
export VLLM_ATTENTION_BACKEND=TRITON_ATTN
export EXTRA_NVCCFLAGS="--allow-unsupported-compiler"
export VLLM_USE_FLASHINFER=0

# NO trailing spaces after backslashes
python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --tokenizer "$MODEL_PATH" \
    --served-model-name "$SERVED_MODEL_NAME" \
    --dtype auto \
    --tensor-parallel-size 1 \
    --max-model-len 4096 \
    --max-num-seqs $GPU_BATCH_SIZE \
    --gpu-memory-utilization 0.90 \
    --enable-prefix-caching \
    --no-enable-log-requests \
    --port $VLLM_PORT \
    --trust-remote-code \
    --enforce-eager \
    > "${OUTPUT_DIR}/vllm_${SLURM_JOB_ID}.log" 2>&1 &

VLLM_PID=$!
echo "[$(date +%H:%M:%S)] vLLM starting (PID=$VLLM_PID)..."

# Trap set IMMEDIATELY after PID is known
trap "echo 'Shutting down vLLM (PID=$VLLM_PID)...'; kill $VLLM_PID 2>/dev/null; wait $VLLM_PID 2>/dev/null" EXIT

# =============================================================================
# WAIT FOR SERVER
# =============================================================================

echo "[$(date +%H:%M:%S)] Waiting for vLLM (max ${MAX_WAIT}s)..."
ELAPSED=0
while true; do
    # Check process still alive
    if ! kill -0 $VLLM_PID 2>/dev/null; then
        echo "ERROR: vLLM process died! Last 50 lines:"
        tail -n 50 "${OUTPUT_DIR}/vllm_${SLURM_JOB_ID}.log"
        exit 1
    fi

    # Check timeout
    if [ $ELAPSED -ge $MAX_WAIT ]; then
        echo "ERROR: Timeout after ${MAX_WAIT}s. Last 50 lines:"
        tail -n 50 "${OUTPUT_DIR}/vllm_${SLURM_JOB_ID}.log"
        exit 1
    fi

    STATUS=$(curl -s -o /dev/null -w "%{http_code}" \
             --connect-timeout 2 \
             http://localhost:${VLLM_PORT}/v1/models)

    if [ "$STATUS" = "200" ]; then
        echo "[$(date +%H:%M:%S)] vLLM ready after ${ELAPSED}s"
        break
    fi

    sleep 5
    ELAPSED=$((ELAPSED + 5))
    echo "  ... ${ELAPSED}s elapsed (HTTP ${STATUS:-000})"
done

# =============================================================================
# RUN SIMULATION
# =============================================================================

echo "[$(date +%H:%M:%S)] Starting simulation..."

python run_cluster.py \
    --n_runs        $N_RUNS \
    --start_run     $START_RUN \
    --provider      vllm \
    --model         "$SERVED_MODEL_NAME" \
    --vllm_port     $VLLM_PORT \
    --prompt_type   $PROMPT_TYPE \
    --output_dir    "$OUTPUT_DIR" \
    --max_steps     $MAX_STEPS \
    --pillar_strat  3 \
    --max_workers   $PARALLEL_RUNS \
    ${ENABLE_THINKING:+--enable_thinking}

EXIT_CODE=$?

# =============================================================================
# SUMMARY
# =============================================================================

echo ""
echo "=========================================="
echo "  Simulation finished: $(date)"
echo "  Exit code: $EXIT_CODE"
echo "  Output: $OUTPUT_DIR"
echo "  vLLM log: ${OUTPUT_DIR}/vllm_${SLURM_JOB_ID}.log"
echo "=========================================="

exit $EXIT_CODE
