"""
run_simulation.py — Orchestrator for running the simulation N times reliably.

Why not Mesa's batch_run()?
----------------------------
Mesa's batch_run() uses multiprocessing.Pool, which pickles the model object
and sends it to worker processes. Our simulation has two resources that don't
survive pickling cleanly:

  1. SimLogger (open file handles — fixed by lazy opening + __getstate__)
  2. ChatModel / Gemini client (holds an authenticated HTTP session)

More importantly: each step of our simulation calls an LLM API, which is
rate-limited. Running many workers in parallel saturates the API instantly,
causing 429 errors that silently corrupt or drop logs.

This orchestrator runs runs SEQUENTIALLY by default, which:
  - Avoids API rate limiting
  - Gives each run a guaranteed isolated directory (run_id)
  - Produces clean, complete logs for all 100 runs
  - Lets you resume from run K if a crash happens mid-batch

For TRUE parallelism (e.g. multiple API keys, local models), set
`max_workers > 1`.  The code handles this safely because each run
has its own LogConfig(run_id=N).

Usage (from the notebook)
--------------------------
    from run_simulation import RunOrchestrator, BASE_PARAMS
    from Logging.log_config import LogConfig

    cfg = LogConfig(provider="gemini_flash", version=12, base_dir="logs")
    orch = RunOrchestrator(base_config=cfg, params=BASE_PARAMS)
    summary = orch.run(n_runs=100)
    print(summary)
"""

from __future__ import annotations

import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Dict, List, Optional

from Logging.log_config import LogConfig


def existing_run_outputs(cfg: LogConfig) -> List[str]:
    """
    Paths already holding output for cfg's run_id. Step logs are opened in
    append mode and read back to build activist memory, so rerunning a run_id
    on top of old files would mix two runs into one.
    """
    found = []
    for d in (cfg.simulation_log_dir, cfg.memory_raw_dir, cfg.memory_nlp_dir):
        if os.path.isdir(d) and any(os.scandir(d)):
            found.append(d)
    for f in (cfg.model_log, cfg.agent_error_log):
        if os.path.isfile(f) and os.path.getsize(f) > 0:
            found.append(f)
    return found


def clear_run_outputs(cfg: LogConfig) -> None:
    """Delete the output of cfg's run_id only (used by --overwrite)."""
    import shutil
    for d in (cfg.simulation_log_dir, cfg.memory_raw_dir, cfg.memory_nlp_dir):
        shutil.rmtree(d, ignore_errors=True)
    for f in (cfg.model_log, cfg.agent_error_log):
        if os.path.isfile(f):
            os.remove(f)


def _code_revision() -> Dict[str, Any]:
    """Git commit of the code that produced a batch, and whether it had local edits."""
    import subprocess
    root = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"],
                                capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", root, "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True, timeout=10).stdout.strip())
        return {"git_commit": commit or None, "uncommitted_changes": dirty}
    except Exception:
        return {"git_commit": None, "uncommitted_changes": None}


# ── Canonical default parameters ─────────────────────────────────────────────
# Change these here; they propagate to every run automatically.

BASE_PARAMS: Dict[str, Any] = {
    "MaxSteps":          200,
    "PctCitizen":        70,
    "PctActivist":       0.8,
    "PctPolice":         4,
    "PctPillar":         1.53,
    "MaxJailTerm":       10,
    "StartLegitimacy":   0.56,
    "PctFindNV":         40,
    "PctTargetNV":       25,
    "PctKillNV":         10,
    "BackfireCoeff":     0.99,
    "valueF":            0.0706,
    "ProtestCycle":      8.9,
    "ProtestDuration":   1,
    "nNVthreshold":      1,
    "DefectThresh":      0.05,
    "PeerPressureNum":   3.46,
    "DelayStartMax":     5,
    "NVSuccessPct":      10,
    "PillarProxStrat":   3,
    "DefectThreshStDev": 0.01,
    "ActivistSearchVision": 10,
    "PctFickle":         100,
    "PctImmedProtest":   5,
    "dataCollectorType": "batchRun",
}



# ── Per-run result record ─────────────────────────────────────────────────────

@dataclass
class RunResult:
    run_id:        int
    seed:          Optional[int]
    victory:       int              # 0=undefined 1=regime 2=resistance 3=timeout (MaxSteps reached)
    outcome:       str              # "resistance" | "regime" | "timeout" | "error"
    steps_run:     int
    duration_s:    float
    log_dir:       str
    error:         Optional[str]    = None


# ── Worker function (must be top-level for multiprocessing pickle) ────────────

def _run_one(
    run_id: int,
    params: Dict,
    cfg_kwargs: Dict,
    seed: Optional[int],
    llm_kwargs: Optional[Dict] = None,
    use_memory: bool = True,
) -> RunResult:
    """
    Execute a single simulation run.  Runs inside a worker process when
    max_workers > 1, or in the main process when sequential.

    We import NVResistanceModel HERE (inside the function) rather than at
    module top-level.  This means the import (and any module-level side
    effects) happens inside the worker process, not in the parent.
    """
    from resistance_model import NVResistanceModel
    cfg = LogConfig(**{**cfg_kwargs, "version": run_id})
    cfg.create_all_dirs()
    cfg.reset_run_logs()

    t0 = time.time()
    model = None
    try:
        model = NVResistanceModel(
            log_config=cfg,
            seed=seed,
            **{k: v for k, v in params.items() if k != "dataCollectorType"},
            dataCollectorType="batchRun",
            llm_kwargs=llm_kwargs,
            use_memory=use_memory,
        )

        while model.running:
            model.step()

        outcome = model.get_final_victory_status()
        steps   = model.schedule.steps
        victory = model.victory

    except Exception as exc:
        tb = traceback.format_exc()
        # Write crash info to the model log before giving up
        if model is not None and hasattr(model, "logger"):
            model.logger.log_model_init(f"CRASH at step {getattr(model.schedule, 'steps', '?')}: {tb}")
        outcome = "error"
        steps   = getattr(getattr(model, "schedule", None), "steps", 0)
        victory = -1
        return RunResult(
            run_id=run_id, seed=seed, victory=victory, outcome=outcome,
            steps_run=steps, duration_s=time.time() - t0,
            log_dir=cfg._experiment_root, error=tb,
        )
    finally:
        if model is not None and hasattr(model, "logger"):
            model.logger.close()

    return RunResult(
        run_id=run_id, seed=seed, victory=victory, outcome=outcome,
        steps_run=steps, duration_s=time.time() - t0,
        log_dir=cfg._experiment_root, error=None,
    )


# ── Orchestrator ──────────────────────────────────────────────────────────────

class RunOrchestrator:
    """
    Runs the simulation N times, each in its own isolated log directory.

    Parameters
    ----------
    base_config  : LogConfig template.  run_id is overridden per run.
    params       : Model parameters dict (see BASE_PARAMS above).
    seeds        : Optional list of seeds.  If None, seeds 0…n_runs-1 are used.
    max_workers  : 1 = sequential (recommended for API-based LLMs).
                   N > 1 = N parallel workers (safe only with local models or
                   when you have N separate API keys configured).
    start_run_id : Resume from this run_id (skip already-completed runs).
    llm_kwargs   : Provider constructor arguments (model, base_url, ...).
                   Must not contain secrets; keys are read from .env.
    use_memory   : Whether activists receive memory in their prompt.
    overwrite    : If False (default), refuse to start when any requested
                   run_id already has output. If True, delete that output first.
    """

    def __init__(
        self,
        base_config:   LogConfig,
        params:        Dict[str, Any] = None,
        seeds:         Optional[List[int]] = None,
        max_workers:   int = 1,
        start_run_id:  int = 0,
        llm_kwargs:    Optional[Dict[str, Any]] = None,
        use_memory:    bool = True,
        overwrite:     bool = False,
    ):
        self.base_config  = base_config
        self.params       = params or BASE_PARAMS
        self.seeds        = seeds
        self.max_workers  = max_workers
        self.start_run_id = start_run_id
        self.llm_kwargs   = dict(llm_kwargs or {})
        self.use_memory   = use_memory
        self.overwrite    = overwrite
        self.base_log_dir = self.base_config._experiment_root

    def run(self, n_runs: int = 100) -> "BatchSummary":
        run_ids = list(range(self.start_run_id, self.start_run_id + n_runs))
        seeds   = (
            self.seeds[:n_runs]
            if self.seeds
            else list(range(self.start_run_id, self.start_run_id + n_runs))
        )

        # Serialise LogConfig to plain dict for safe pickling across processes
        cfg_kwargs = {
            "provider":    self.base_config.provider,
            "version":     self.base_config.version,
            "memory":      self.base_config.memory,
            "prompt_type": self.base_config.prompt_type,
            "vision":      self.base_config.vision,
            "base_dir":    self.base_config.base_dir,
        }

        # Never mix a new run into an old run's files.
        conflicts = {}
        for run_id in run_ids:
            cfg = LogConfig(**{**cfg_kwargs, "version": run_id})
            found = existing_run_outputs(cfg)
            if found:
                conflicts[run_id] = (cfg, found)
        if conflicts:
            if not self.overwrite:
                ids = sorted(conflicts)
                example = conflicts[ids[0]][1][0]
                raise FileExistsError(
                    f"{len(ids)} run_id(s) already have output under "
                    f"{self.base_log_dir} (e.g. run {ids[0]}: {example}). "
                    f"Choose another --start_run or --output_dir, or pass "
                    f"--overwrite to delete the output of these run_ids: {ids}"
                )
            print(f"[RunOrchestrator] --overwrite: clearing output of "
                  f"{len(conflicts)} run_id(s): {sorted(conflicts)}")
            for cfg, _ in conflicts.values():
                clear_run_outputs(cfg)

        results: List[RunResult] = []
        total   = len(run_ids)

        print(f"[RunOrchestrator] Starting {total} runs "
              f"({'sequential' if self.max_workers == 1 else f'{self.max_workers} workers'})")
        batch_t0 = time.time()

        if self.max_workers == 1:
            # ── Sequential path (default, safest for API-rate-limited LLMs) ──
            for i, (run_id, seed) in enumerate(zip(run_ids, seeds)):
                print(f"  Run {run_id:4d} / {run_ids[-1]}  (seed={seed})", end="  ", flush=True)
                result = _run_one(run_id, self.params, cfg_kwargs, seed,
                                  self.llm_kwargs, self.use_memory)
                results.append(result)
                status = "✓" if result.error is None else "✗ ERROR"
                print(f"{status}  {result.outcome:<12}  {result.duration_s:.1f}s  "
                      f"[{i+1}/{total}]")
                if result.error:
                    print(f"    └─ {result.error.splitlines()[-1]}")

        else:
            # ── Parallel path (only for local / rate-unlimited models) ────────
            with ProcessPoolExecutor(max_workers=self.max_workers) as pool:
                futures = {
                    pool.submit(_run_one, run_id, self.params, cfg_kwargs, seed,
                                self.llm_kwargs, self.use_memory): run_id
                    for run_id, seed in zip(run_ids, seeds)
                }
                for fut in as_completed(futures):
                    result = fut.result()
                    results.append(result)
                    status = "✓" if result.error is None else "✗ ERROR"
                    print(f"  Run {result.run_id:4d}  {status}  {result.outcome:<12}  "
                          f"{result.duration_s:.1f}s  [{len(results)}/{total}]")

        summary = BatchSummary(
            results=results,
            total_duration_s=time.time() - batch_t0,
            base_log_dir=self.base_log_dir,
        )
        summary.save(self.base_config, settings={
            "provider":    self.base_config.provider,
            "prompt_type": self.base_config.prompt_type,
            "memory":      self.base_config.memory,
            "vision":      self.base_config.vision,
            "llm_kwargs":  self.llm_kwargs,
            "use_memory":  self.use_memory,
            "params":      self.params,
            "seeds":       seeds,
            "code":        _code_revision(),
        })
        summary.print()
        return summary


# ── Batch summary ─────────────────────────────────────────────────────────────

@dataclass
class BatchSummary:
    results:          List[RunResult]
    total_duration_s: float
    base_log_dir:     str

    @property
    def n_resistance(self) -> int:
        return sum(1 for r in self.results if r.outcome == "resistance")

    @property
    def n_regime(self) -> int:
        return sum(1 for r in self.results if r.outcome == "regime")

    @property
    def n_timeout(self) -> int:
        return sum(1 for r in self.results if r.outcome == "timeout")

    @property
    def n_errors(self) -> int:
        return sum(1 for r in self.results if r.outcome == "error")

    @property
    def n_total(self) -> int:
        return len(self.results)

    def print(self) -> None:
        print("\n" + "=" * 60)
        print(f"  Batch complete: {self.n_total} runs in {self.total_duration_s:.1f}s")
        print(f"  Resistance wins : {self.n_resistance:3d} / {self.n_total}")
        print(f"  Regime wins     : {self.n_regime:3d} / {self.n_total}")
        print(f"  Timeouts        : {self.n_timeout:3d} / {self.n_total}  (MaxSteps, no winner)")
        print(f"  Errors          : {self.n_errors:3d} / {self.n_total}")
        if self.n_errors:
            print("  Errored run_ids:", [r.run_id for r in self.results if r.outcome == "error"])
        print("=" * 60)

    def save(self, cfg: LogConfig, settings: Optional[Dict[str, Any]] = None) -> None:
        """
        Write a JSON summary file next to the run directories. `settings`
        records how the batch was produced (model, prompt, parameters, code
        revision) so each figure can be traced back to its runs.
        """
        summary_dir = cfg._experiment_root
        os.makedirs(summary_dir, exist_ok=True)
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(summary_dir, f"batch_summary_{ts}.json")

        payload = {
            "timestamp":        ts,
            "n_runs":           self.n_total,
            "n_resistance":     self.n_resistance,
            "n_regime":         self.n_regime,
            "n_timeout":        self.n_timeout,
            "n_errors":         self.n_errors,
            "total_duration_s": round(self.total_duration_s, 2),
            "settings":         settings or {},
            "runs": [
                {
                    "run_id":     r.run_id,
                    "seed":       r.seed,
                    "victory":    r.victory,
                    "outcome":    r.outcome,
                    "steps_run":  r.steps_run,
                    "duration_s": round(r.duration_s, 2),
                    "log_dir":    r.log_dir,
                    "error":      r.error,
                }
                for r in self.results
            ],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"  Batch summary saved → {path}")
