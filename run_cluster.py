"""
run_cluster.py — CLI entry point for local and SLURM cluster runs.

Handles provider selection, LogConfig construction, and delegates to
RunOrchestrator. API keys are never passed on the command line: they are
read from .env (see .env.example) inside each worker process.

Usage (open-weight model served by vLLM, from a SLURM script)
-------------------------------------------------------------
    python run_cluster.py --provider vllm --vllm_port 8000 \\
        --prompt_type CoT --n_runs 10 --output_dir SimulationLogs/my-model

Usage (closed-weight API models; set the key in .env first)
-----------------------------------------------------------
    python run_cluster.py --provider openai    --model gpt-4o            --max_workers 1
    python run_cluster.py --provider gemini    --model gemini-2.5-flash  --max_workers 1
    python run_cluster.py --provider anthropic --model claude-sonnet-5-6 --max_workers 1
"""

from __future__ import annotations

import argparse
import sys

from LLM.chat_model import PROVIDERS
from LLM.env import load_project_env

# ── Parse arguments ───────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="NV Resistance Simulation — Cluster Runner")
    p.add_argument("--n_runs",      type=int,   default=10,
                   help="Number of simulation runs")
    p.add_argument("--start_run",   type=int,   default=0,
                   help="Starting run_id (for resuming)")
    p.add_argument("--provider",    type=str,   default="vllm", choices=PROVIDERS,
                   help="LLM provider")
    p.add_argument("--model",       type=str,   default=None,
                   help="Model ID or local path. Default: provider default or the "
                        "*_MODEL variable in .env. For vllm the server decides; "
                        "if given, it must match the served model name.")
    p.add_argument("--vllm_port",   type=int,   default=8000,
                   help="vLLM server port (vllm provider only)")
    p.add_argument("--max_tokens",  type=int,   default=None,
                   help="Max output tokens. Default: provider default")
    p.add_argument("--prompt_type", type=str,   default="CoT",
                   choices=["ZeroShot", "CoT"],
                   help="Prompt type")
    p.add_argument("--output_dir",  type=str,   default="SimulationLogs",
                   help="Base directory for all log output")
    p.add_argument("--max_workers", type=int,   default=10,
                   help="Parallel workers (1=sequential, >1=parallel). "
                        "Use 1 for rate-limited API providers.")
    p.add_argument("--max_steps",   type=int,   default=200)
    p.add_argument("--pillar_strat",type=int,   default=3,
                   help="PillarProxStrat (3=LLM-guided)")
    p.add_argument("--memory",      type=str,   default="stateful",
                   choices=["stateful", "stateless"],
                   help="stateful = activists receive memory in the prompt")
    p.add_argument("--enable_thinking", action="store_true",
                   help="vllm + Qwen3 only: turn the thinking phase on "
                        "(off by default, as in the reported runs)")
    p.add_argument("--overwrite",   action="store_true",
                   help="Delete existing output of the requested run_ids before "
                        "running. Without it the run stops if any output exists.")
    return p.parse_args()


# ── Provider settings ─────────────────────────────────────────────────────────
def build_llm_kwargs(args) -> dict:
    """
    Provider constructor arguments, forwarded to NVResistanceModel and built
    inside each worker process. Contains no secrets, so it is safe to pickle.
    """
    kwargs: dict = {}
    if args.provider == "vllm":
        kwargs.update({
            "base_url":    f"http://localhost:{args.vllm_port}",
            "temperature": 0.0,
            "max_tokens":  args.max_tokens or 1024,
            "enable_thinking": args.enable_thinking,
        })
        if args.model:
            kwargs["model"] = args.model   # checked against the server
    elif args.provider == "huggingface":
        kwargs.update({
            "quantization":   "4bit",
            "max_new_tokens": args.max_tokens or 150,
        })
        if args.model:
            kwargs["model_name"] = args.model
    else:  # openai, gemini, anthropic, ollama
        kwargs["temperature"] = 0.0
        if args.model:
            kwargs["model"] = args.model
        if args.max_tokens and args.provider in ("openai", "anthropic"):
            kwargs["max_tokens"] = args.max_tokens
    return kwargs


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    load_project_env()   # API keys and tokens come from .env only

    from Logging.log_config import LogConfig
    from run_simulation import RunOrchestrator, BASE_PARAMS

    log_cfg = LogConfig(
        provider    = f"{args.provider}",
        prompt_type = args.prompt_type,
        memory      = args.memory,
        vision      = "vision-4",
        base_dir    = args.output_dir,
    )

    params = dict(BASE_PARAMS)
    params.update({
        "MaxSteps":       args.max_steps,
        "PillarProxStrat": args.pillar_strat,
    })

    print(f"\n{'='*60}")
    print(f"  Provider    : {args.provider}")
    print(f"  Model       : {args.model or '(provider default)'}")
    print(f"  Prompt type : {args.prompt_type}")
    print(f"  Runs        : {args.start_run} → {args.start_run + args.n_runs - 1}")
    print(f"  Output      : {args.output_dir}")
    print(f"{'='*60}\n")

    orchestrator = RunOrchestrator(
        base_config  = log_cfg,
        params       = params,
        max_workers  = args.max_workers,
        start_run_id = args.start_run,
        llm_kwargs   = build_llm_kwargs(args),
        use_memory   = args.memory == "stateful",
        overwrite    = args.overwrite,
    )

    try:
        summary = orchestrator.run(n_runs=args.n_runs)
    except FileExistsError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0 if summary.n_errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
