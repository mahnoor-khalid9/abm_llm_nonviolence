# Run a simulation batch on Unity

Start with the [root guide](../README.md) for prerequisites and credentials.
Use this workflow to generate new runs. For existing runs, go straight to
[analysis](../Analysis/README.md).

## Before submitting

Run commands from the checkout root on Unity. You need a Slurm account,
a writable work allocation, Python and CUDA modules, network access for setup,
and an appropriate GPU allocation for inference. The scripts also use Bash,
GNU stat, curl, lsof and NVIDIA command-line tools.

1. Inspect the `#SBATCH` directives and module versions. Check current Unity
   availability with `sinfo` and account limits before choosing resources.
   The launchers request the `gpu-highvram` partition, which holds Unity's
   48 GB and 80 GB GPUs (the `gpu` partition had none in December 2026).
   Replace personal email, account, home and work paths in your local copies.
   Keep `VENV_PATH` consistent between setup and launch. Use work storage for
   the large environment, weights, caches and results.
2. Set up the [Unity credentials](../README.md#credentials-for-inference).
   The launchers resolve the checkout through `PROJECT_DIR` or
   `SLURM_SUBMIT_DIR`. The helper reads the checkout's private configuration
   before Hub requests or vLLM startup. Avoid printing the environment.
3. Choose `MODEL_NAME`, `PROMPT_TYPE`, `START_RUN`, `N_RUNS`, `MAX_STEPS`
   and worker count. Each can be set at submission (see below) without
   editing the script. `run_cluster.py` refuses to start if any requested
   run ID already has output in `OUTPUT_DIR`, because step logs are appended
   and read back into activist memory. Pick new IDs or a new `OUTPUT_DIR`,
   or pass `--overwrite` to delete only those runs' output.

Preflight from the checkout root. On Unity direct the relative `logs/` path
to work storage for large jobs. Create it before submission because Slurm
opens the output files before the shell runs.

```bash
mkdir -p logs
export PROJECT_DIR="$PWD"
for script in slurm/*.sh slurm/*.slurm; do
  bash -n "$script" || break
done
```

## Select the entry point

| Script | Purpose and current defaults |
|---|---|
| [submit_setup.slurm](submit_setup.slurm) | Runs [setup_unity.sh](setup_unity.sh) to install dependencies and download the selected checkpoint |
| [run_unity_8B.slurm](run_unity_8B.slurm) | ~8B models on a 48 GB GPU. Default `MODEL_NAME=Llama-3.1-8B-Instruct`, IDs 1–100, 25 workers |
| [run_unity_70B.slurm](run_unity_70B.slurm) | Large quantized models on an 80 GB GPU. Default `MODEL_NAME=Llama-3.1-70B-Instruct-AWQ-INT4`, IDs 1–100, 10 workers |
| [submit.sh](submit.sh) | Wrapper around `sbatch` that adds e-mail alerts when `NOTIFY_EMAIL` is set in `.env` |

All scripts read machine-specific settings from the project `.env`
(see [.env.example](../.env.example)): `WORK_DIR` (models, caches and
`SimulationLogs/`), `VENV_PATH`, optional `HF_HOME`, `HF_TOKEN` and
`NOTIFY_EMAIL`. They stop with a clear message if a required value is missing.

Setup creates or reuses a virtual environment (`setup_unity.sh` also accepts
`HF_MODEL_DIR=<hub repo>` in the environment), installs
[requirements.txt](../requirements.txt) plus the vLLM GPU stack named in its header, may append cache settings to
`~/.bashrc`, and downloads to `WORK_DIR/models/MODEL_NAME`. Its default
Hub repository is `mistralai/Ministral-3-8B-Reasoning-2512`. Obtain gated
access first. Other launchers require their own matching checkpoints.
Check that the CUDA module, PyTorch wheel and driver are compatible.

After reviewing these effects, submit setup if needed.

```bash
bash slurm/submit.sh slurm/submit_setup.slurm
squeue --me
```

Wait for successful completion and check the model files and setup logs.
`MODEL_NAME` is the folder name under `$WORK_DIR/models/` and becomes the
served model name. Start with a short smoke test into a separate folder:

```bash
MODEL_NAME=Llama-3.1-8B-Instruct N_RUNS=2 PARALLEL_RUNS=2 MAX_STEPS=5 \
  OUTPUT_DIR="$WORK_DIR/SimulationLogs/smoke_test/Llama-3.1-8B-Instruct_ZeroShot" \
  bash slurm/submit.sh --time=00:45:00 slurm/run_unity_8B.slurm
squeue --me
```

Then launch the full batch, for example one per model and prompt:

```bash
MODEL_NAME=Qwen3-8B PROMPT_TYPE=ZeroShot bash slurm/submit.sh slurm/run_unity_8B.slurm
```

Qwen3 runs with thinking off, as in the reported runs. Set
`ENABLE_THINKING=1` to turn it on.

## Check what ran

The launchers start vLLM, wait for readiness, then invoke
[run_cluster.py](../run_cluster.py) with movement strategy 3. Each worker
creates a Mesa model and an [LLM provider](../LLM/README.md). The provider
stops if the server's model differs from `MODEL_NAME`. Launchers default to
ZeroShot; set `PROMPT_TYPE=CoT` for chain-of-thought.
These launcher defaults do not identify the historical manuscript batches.

| Location | What to check |
|---|---|
| `logs/setup_<job>.out` and `.err` | Package installation, download and verification |
| `logs/sim_<job>.out` and `.err` | Worker startup, run counts and errors |
| `OUTPUT_DIR/vllm_<job>.log` | Model loading, server readiness and failures |
| `OUTPUT_DIR/vllm/<prompt>/stateful/vision-4/` | Batch summary JSON, ModelLogging and AgentsLogging |

Each `batch_summary_<timestamp>.json` records the provider settings, model
parameters, seeds and Git commit (with a flag for uncommitted changes).
Compare requested IDs with summary entries, seeds, error fields and terminal
codes (1 regime, 2 resistance, 3 timeout). Inspect agent error logs for exhausted retries even when the job exits
successfully. Preserve the launch script, Git revision, package versions,
checkpoint revision, prompts and job ID with the batch. Follow the
[staging layout](../Analysis/README.md#stage-a-writable-analysis-copy) before
opening the analysis notebooks.
