# Rebuild analysis from saved runs

Use the [install](../README.md#install)
([requirements.txt](../requirements.txt); no GPU packages needed). pandas and NumPy
handle parsing, summaries and the logistic fits. Matplotlib and seaborn draw
the figures. You do not need an inference service. Start each notebook with its working directory set to `Analysis/`.
Check with `from pathlib import Path; print(Path.cwd())` before running cells.

Cell numbers below count **all cells from 1**, including Markdown, in checkout
order. They are independent of the saved execution counters. Run selected cells
in fresh kernels. Some alternate plots overwrite the same files, and two agent
cells invoke pip. Skip those installation cells.

## Locate the inputs

For external access, follow the [data request instructions](../README.md#reproduce-the-manuscript-analysis).
Authorized Unity users can inspect these directories under
`$WORK_DIR/` (set in `.env`):

- `SimulationLogs/` is the current launch destination.
- `SimulationLogs_10thMay/` and `SimulationLogs_15thMay/` contain historical
  batches. Seventeen unpacked batch summaries were found across the archives.
  They contain seeds and outcomes but do not identify exact prompt revisions.
- The separate `Analysis/` on that storage differs from this checkout.
  Record which source revision you use.

For a parser check, an existing input relative to `SimulationLogs_15thMay/` is

```text
Llama-3.1-8B-Instruct_ZeroShot/vllm/ZeroShot/stateful/vision-4/ModelLogging/unstructured-logs/model_simulation_log_v1.txt
```

For a small parser check, stage just versions 1 and 2 from that same
directory. Compare the row counts and final `victory` values in the resulting
CSVs with the matching batch summary.

| File | State rows | Final code |
|---|---:|---:|
| `model_state_v1.csv` | 154 | 1 |
| `model_state_v2.csv` | 65 | 2 |

These runs are useful for testing both outcomes. Their presence does not
establish inclusion in the manuscript. Confirm run IDs, exclusions,
population counts, model revisions and prompt files with the authors. Keep
`_x`, `world_prompt` and other variants separate until their meanings are verified.

## Stage a writable analysis copy

Keep the originals and matching `batch_summary_*.json` files intact. On Unity
stage the selected runs on persistent work storage. Point the checkout's
ignored `SimulationLogs` path at that staged tree, for example with a symlink
when that path is absent. Use this layout relative to the checkout root.

```text
SimulationLogs/<experiment>/<prompt>/stateful/vision-4/
├── batch_summary_<timestamp>.json
├── ModelLogging/
│   ├── unstructured-logs/model_simulation_log_v<N>.txt
│   └── structured/
│       ├── ModelLogs/model_state_v<N>.csv
│       └── DefectionLogs/defection_events_v<N>.csv
└── AgentsLogging/simulation_log/
    ├── unstructured/v<N>/step_<S>.txt
    └── structured/activists_logs/activists_logs_v<N>.csv
```

For the Unity sample above, map the directory **inside** `vllm/` to the
experiment directory in the staged tree. The notebooks expect the prompt
immediately below the experiment. Match case exactly on Linux. For example,
the sample's `Llama-3.1-8B-Instruct_ZeroShot` differs from the analysis
directory name below. Document any mapping you make.

| Experiment directory used by the checked-in configuration | Prompt | Success plots and tables | Agent plots |
|---|---|---|---|
| `gemini-2.5-flash` | ZeroShot | Yes | Yes |
| `llama3.1-8B-Instruct_ZeroShot` | ZeroShot | Yes | Yes |
| `llama3.1-8B-Instruct_CoT` | CoT | Yes | Yes |
| `llama-3.1-70B-Instruct-AWQ-INT4_ZeroShot` | ZeroShot | No | Yes |
| `qwen3-8B_ZeroShot` | ZeroShot | Yes | Yes |
| `Qwen2.5-32B-Instruct-AWQ_ZeroShot` | ZeroShot | No | Yes |

Reasoning labels follow what the code sent: Gemini ran with dynamic thinking
(`thinking_budget=-1`), so it is labelled "Internal Reasoning". Qwen3 ran with
`enable_thinking=False`, so it is labelled plain ZeroShot. The table documents
code defaults, not an approved manuscript mapping.

## Convert raw logs to CSV

Skip this step for complete structured data. For each experiment set
`PROVIDER` to the **experiment directory name** and `PROMPT_TYPE` to the
second column. Leave only one active assignment per setting. The last of
several assignments wins in the agent parser.

1. Run cell 2 of [model_logs.ipynb](model_logs.ipynb), headed
   `parse_model_logs.py`. It discovers model text files and writes the two
   structured model CSVs above.
2. Run cell 1 of [agent_logs.ipynb](agent_logs.ipynb) to parse step events.
   It writes one flat CSV per run under `structured/activists_logs/` and PNGs
   under `structured/pillars_interaction/`. It only discovers positive run
   IDs. Account for run 0 separately if it exists.
3. Compare the discovered IDs, step counts and final victory codes with the
   batch summaries. Codes 1, 2 and 3 mean regime victory, resistance victory
   and draw. Reject incomplete runs ending in 0 and check inference errors.
   The binary success analysis counts only 2 as a win. Require a simultaneous
   `resistanceSize` column because the fallback can combine different peaks.

## Regenerate model figures and tables

[probability_win_analysis.py](probability_win_analysis.py) produces every
success figure and table in one command. It reads runs 1–100 of each
condition in its `CONFIGS` and writes to `Analysis/outputs/`. Run it from any
directory on a workstation or an allocated compute node (the 1200 dpi TIFFs
need memory):

```bash
SIMULATION_LOGS="$WORK_DIR/SimulationLogs" MPLBACKEND=Agg \
  python Analysis/probability_win_analysis.py
```

`SIMULATION_LOGS` defaults to `SimulationLogs/` in the checkout, and
`ANALYSIS_OUTPUT_DIR` overrides the output folder. The model notebook
(cell 7 onward) calls the same functions.

| Result | File in `Analysis/outputs/` |
|---|---|
| Success vs peak participation | `success_curves.pdf`, and `success_curves_with_ci.pdf` with 95% bands (+ `.tif`) |
| Per-run peak and outcome for each condition | `runs_<condition>.csv` |
| Wins, fitted probability range and coefficients | `table_success_summary.csv` and `.tex` |
| Curve differences from the historical reference | `table_error_metrics.csv` and `.tex` |
| Absolute error plot | `error_curves.pdf` and `.tif` |

**Method.** A run succeeds if any step has `victory == 2`. Regime wins (1)
and timeouts (3) are non-successes. P(success) is fitted against
log10(peak participation %) by unpenalized maximum-likelihood logistic
regression. The 95% intervals are pointwise delta-method bands from the
inverse Fisher information. The fit warns if the data are separated, in
which case the coefficients are unreliable. Earlier versions used
scikit-learn's default L2 penalty and a fixed interval width;
`legacy_l2=True` reproduces the old curves for comparison.

The historical curve is the fixed reference `logit P = 0.6 + 0.6 × x`. No
NAVCO observations are fetched, so no interval is reported for it. Cite the
coefficients' source in the manuscript.

**Check the denominator.** Participation is divided by `SIM_POPULATION =
1217`. With the default parameters the model creates 1,120 citizens and 13
activists (1,133), or 1,221 agents including police and pillars. Confirm which
denominator the manuscript intends.

For defection order, depth and set plots, inspect the separate paths and model
lists in model notebook cells 21 and 24–26 before running the relevant cell.
They do not all inherit the success module's `CONFIGS`.

## Regenerate agent figures and performance tables

Check the six paths in [paper_style.py](paper_style.py) first. The plotting
helper was reconstructed from notebook outputs and standalone plots. Confirm
styling against the manuscript. Its cells glob all matching CSVs, so stage
only the intended runs. Compare counts with the model analysis.

| Agent notebook cell | Product in Analysis/ |
|---|---|
| 4, `targeting_composition_stacked.py` | `targeting_composition_stacked.pdf` and `.png` |
| 8, `figure_invalid_targeting.py` | `figure_invalid_targeting.pdf` and `.png` |
| 16 and 18, after checking their own `CONFIGS` | `fig_cta_heatmap_all_models` and `fig_pillar_distribution` in PDF and PNG |
| 24, `table_llm_performance.py` | `llm_performance_raw.csv` and `table_llm_performance.tex` |

Cell 25 is an alternative layout that replaces the same TeX file. Preserve
the first version before comparing. Save the selected cell numbers, source
revision, package versions and run IDs alongside the final figures.
