# A Hybrid Generative Agent-Based Model of Nonviolent Resistance

**Activist agents that decide using a language model, inside a rule-based simulation of a nonviolent campaign.**

**Repository:** [github.com/mahnoor-khalid9/abm_llm_nonviolence](https://github.com/mahnoor-khalid9/abm_llm_nonviolence)

This project extends the nonviolent resistance agent-based model of Chenoweth, Hocking & Marks (2022). In that model, activists follow fixed if-then rules. Here, activists are controlled by a large language model (LLM) that reasons over what is happening around it, described in words. Mesa simulates activists, citizens, police and institutional pillars, and the analysis compares simulated success curves with historical campaigns (NAVCO 1.2).

**To try it,** start with the [smallest working example](#smallest-working-example), which needs no model, API key or GPU, then [run a simulation](#run-a-simulation) locally with Ollama, vLLM or a closed-weight API. If you have saved runs, you can reproduce the analysis without running the simulation again.

| Where to look | What you can do |
|---|---|
| [Analysis guide](Analysis/README.md) | Parse saved logs and regenerate figures and tables |
| [Run a simulation](#run-a-simulation) | Run one simulation or a batch locally with Ollama, vLLM or a closed-weight API |
| [nonviolent_local.ipynb](nonviolent_local.ipynb) | Watch one run interactively on the grid, with any backend |
| [Unity Slurm guide](slurm/README.md) | Prepare a checkpoint and launch batches on Unity |
| [LLM guide](LLM/README.md) and [Prompts](Prompts/) | Select a provider, inspect prompts and interpret decisions |
| [Logging](Logging/log_config.py) | Find run logs, error logs and per-step memories |
| [run_cluster.py](run_cluster.py) and [run_simulation.py](run_simulation.py) | Parse CLI arguments and assign seeded runs to workers |
| [resistance_model.py](resistance_model.py) and [agent_based.py](agent_based.py) | Inspect the Mesa scheduler, population, agent rules and victory conditions |

---

## Why this model exists

Earlier agent-based models of civil resistance (Epstein → Moro → Chenoweth et al.) use numeric thresholds and deterministic rules for every agent. These models can reproduce whether a campaign succeeds. They cannot show *how* an activist reasons, *why* a movement chooses certain tactics, or *which* institutions it decides to go after. Every regime institution is collapsed into one abstract "pillar", and the only action available is generic protest.

LLM-driven agents ("generative ABMs") can reason in a more human-like way, but they bring three problems:

- **Fidelity:** they drift toward an average persona, or produce fluent output that contradicts the context they were given.
- **Validation:** a stochastic black box inside a simulation is hard to validate.
- **Cost:** making every agent an LLM call is expensive and slow.

This project is designed around those three problems.

## Core ideas

### 1. Decisions based on context instead of thresholds

The rule-based activist moves to the cell closest to the pillar with the lowest defection threshold, which is a number no real activist could ever see. The LLM activist instead gets a written description of its neighbourhood and of its recent past, and picks a move for strategic reasons:

| Rule-based activist (baseline) | LLM-enabled activist (this model) |
|---|---|
| `move to argmin(defectThreshold)` | "The judiciary is still loyal to the regime, suffering citizens are gathering to the north-east, and police were active to the south last step…" |
| Sees numbers | Sees social descriptors |
| One action: protest | Picks a **target group**, a **pillar institution**, a **Gandhian attribute**, and a **nonviolent method** (protest & persuasion / non-cooperation / intervention) |
| No memory | Short-term memory: what it did and what it saw at step *t−1* |

To make this possible, a **linguistic transformation layer** turns the simulation's numeric state into words the LLM can reason about:

| Simulation state | What the LLM sees |
|---|---|
| Citizen grievance ∈ [0, 1] (relative split, recomputed every step) | `suffering` (top ~34%) / `unbothered` (rest) |
| Citizen / activist flags | `active_nonviolent`, `protesting`, `jailed`, `killed` |
| Police defection flag | `active` / `defected` |
| Pillar defection flag + institution type | e.g. `stable: ["Judiciary Institution"]`, `defected: ["Civil Service"]` |
| Grid geometry (toroidal) | Grouped by compass direction (N, NE, …, adjacent), with an explicit `can_move_to` list of valid cells |
| Event log from step *t−1* | Narrative memory, e.g. *"1 resistance member arrested nearby. Fear spreads, so does outrage. Judiciary Institution defected. Law recoils from injustice."* |

The memory narratives are built from **deterministic text templates**, not extra LLM calls, so memory adds no inference cost.

<p align="center">
  <img src="docs/activist_neighborhood.png" alt="An activist agent's view of its neighbourhood, grouped by compass direction, with citizens, police, and stable pillar institutions in each zone" width="800">
</p>

*How an activist sees its surroundings. The neighbourhood is split into compass zones. Each zone shows the citizens (green = suffering, orange = unbothered), police, and pillar institutions in it, along with their status. The LLM weighs these zones and picks a move, here toward the stable Civil Service.*

### 2. Eight concrete pillars instead of one abstract pillar

Following the CANVAS curriculum and Gene Sharp's six sources of power, the single pillar class is replaced by eight institution types. The LLM can reason about what each one does for the regime:

> Educational System · Religious Institution · Business Community · State-Supported Media · Civil Service · Judiciary Institution · Legislative Institution · Local Government

The types are split evenly across the 24 pillar agents (3 each), shuffled, and assigned **independently of the defection threshold**. The label only affects how the LLM reasons. Defection is still decided by the baseline rule (`protesters / neighbours > D`), so no institution is easier to flip by construction.

### 3. Hybrid design: only the activists use the LLM

Only the **activist** class (0.8% of the grid, about 13 agents) calls the LLM. Citizens, police, and pillars (more than 1,200 agents) stay rule-based.

- **Cost:** activists lead campaigns, so they are where reasoning matters most, and they are few, so the number of LLM calls per step stays small.
- **Validation:** grievance dynamics, repression, citizen participation, and defection all follow the published, calibrated baseline rules. The LLM only decides activist movement and intent, so any change in outcomes can be traced back to that one decision.
- **Fidelity:** a four-part system prompt (**role, persona, world knowledge, scenario**) gives every activist the same fixed identity, which limits behavioural drift over a 200-step run.

```
                ┌──────────────────────── Mesa ABM (rule-based) ────────────────────────┐
                │  Citizens (Rule C, NV)   Police (Rule P, D)   Pillars ×8 types (Rule D) │
                └───────────────┬───────────────────────────────────────▲──────────────┘
                     numeric state + event log                     chosen cell
                                │                                       │
                    ┌───────────▼────────────┐               ┌──────────┴──────────┐
                    │ Linguistic transform   │               │ Pydantic validation │
                    │  · directional context │               │ retry → stay in place│
                    │  · template memory     │               └──────────▲──────────┘
                    └───────────┬────────────┘                          │ JSON
                                │  system prompt (role/persona/world/scenario)
                                └──────────────►  LLM activist  ────────┘
                                   + user prompt (memory/context/task)
```

---

## The decision loop at each step

1. **Log → memory.** The previous step's event log is filtered to the events within each activist's vision radius (using toroidal distance) and turned into two narratives: a *self-reflection* on its own last action and a list of *recent events* it witnessed.
2. **State → context.** The activist's neighbourhood is grouped by direction. Each agent's state is replaced by its social descriptor, and only the free cells it can reach are listed.
3. **Prompt.** A fixed system prompt (role, persona, world knowledge, scenario) is combined with a user prompt that fills `{{SELF_REFLECTION}}`, `{{RECENT_EVENTS}}`, and `{{ACTIVIST_LOCAL_CONTEXT}}`.
4. **Decide.** The LLM returns a JSON decision. With **Zero-Shot** prompting it returns the decision directly. With **Chain-of-Thought** prompting it first writes an observation and a strategic intent.
5. **Validate and act.** The output is checked against Pydantic schemas. An invalid position triggers a retry with the error message. After three failed attempts the activist stays where it is. The activist moves, and its decision is written to the event log, where it becomes the next step's memory.
6. **Rule-based world.** Citizens, police, and pillars then act according to the baseline rules (grievance, peer pressure, arrest and kill, defection thresholds).

```json
{
  "reasoning": {
    "observation": "A stable Judiciary Institution is to the north-east with suffering citizens nearby.",
    "strategic_intent": "Moving toward the judiciary with protesters nearby can pull it away from the regime."
  },
  "decision": {
    "chosen_position": [12, 7],
    "target_agent_group": "pillars",
    "target_pillar_institution": "Judiciary Institution",
    "primary_attribute": "Courage",
    "non_violent_action_method": "protest_and_persuasion"
  }
}
```

## Evaluating the model

The logs support evaluation at two levels:

- **Macro level (campaign outcomes):** for each run, compute peak participation (the maximum share of protesting citizens and activists) and the outcome (resistance win, regime win, or timeout). Fit a logistic regression of success on log₁₀(peak participation) and compare the curve with the NAVCO 1.2 historical campaigns ([Analysis/probability_win_analysis.py](Analysis/probability_win_analysis.py)).
- **Micro level (activist behaviour):** from the logged decisions, measure:
  - the **approach rate** of each institution: how often activists move toward it when it is visible
  - the **defection share** of each institution: what fraction of all defections it accounts for
  - the use of **nonviolent methods**, both per campaign and per decision, compared with the Global Nonviolent Action Database
  - the **target mix** across citizens, pillars, police, and activists
  - campaign-level measures such as activist coordination and fatality

The same pipeline works for any LLM and either prompting method, so results can be compared across models and prompting methods.

### Rule-based strategies vs. LLM-guided activists

The baseline model has three rule-based activist strategies (`PillarProxStrat`, set with `--pillar_strat`):

- **0, Random:** move to a random free cell.
- **1, Nearest pillar:** move toward the closest visible pillar.
- **2, Weakest pillar:** use extended vision to find the pillar with the **lowest defection threshold** and move toward it.

Strategy 2 gives the highest success rates in the baseline model. It also depends on something no real activist has: it reads each pillar's internal loyalty threshold directly.

LLM-guided activists never see that threshold. They only see an institution's type (e.g. Judiciary, Civil Service) and whether it is still `stable` or has `defected`, and they decide which pillar to approach based on what each institution does for the regime.

<p align="center">
  <img src="docs/baseline_strategies_success.png" alt="Success probability vs. peak participation for the baseline's rule-based activist strategies 0, 1 and 2, against historical NAVCO data" width="480">
</p>

*Rule-based activist strategies of the baseline model: success probability against log₁₀ peak participation, compared with historical data. Reproduced from Chenoweth, Hocking & Marks (2022), PLOS ONE 17(7): e0269976, published under CC BY 4.0.*

<p align="center">
  <img src="docs/llm_success_curves.png" alt="Success probability vs. peak participation for LLM-guided activists, three LLMs under Zero-Shot and Chain-of-Thought prompting, against NAVCO 1.2" width="900">
</p>

*LLM-guided activists (strategy 3): Llama-3.1-8B-Instruct, Ministral-8B-Instruct and Qwen3-8B under Zero-Shot and Chain-of-Thought prompting, 100 runs each, compared with NAVCO 1.2. Dots show the win or loss of individual runs. This overview figure was made with an earlier version of the analysis, whose historical band had a fixed width. To regenerate the success curves and tables with fitted 95% intervals, see the [analysis guide](Analysis/README.md#regenerate-model-figures-and-tables).*

In these runs, above about 1% peak participation (log₁₀ ≥ 0), the LLM-guided curves reach the same high success levels as the weakest-pillar strategy (around 90% and above). The LLM activists get there by reasoning over observable, institution-level information, without being given the regime's hidden loyalty values. At the lowest participation levels, their curves start lower, closer to the random and nearest-pillar strategies and to the historical baseline.

---

## Repository layout

```
├── resistance_model.py         NVResistanceModel: grid, schedule, grievance labels, pillar assignment, victory
├── agent_based.py              Citizen / Activist / Police / Pillar agents; builds the LLM's directional context
├── run_simulation.py           RunOrchestrator + BASE_PARAMS: seeded, isolated runs and the batch summary
├── run_cluster.py              Command-line entry point (local runs and the Slurm scripts)
├── nonviolent_local.ipynb      Interactive notebook: live grid view of one run, or a small batch
│
├── LLM/
│   ├── chat_model.py           build_provider() factory + ChatModel wrapper
│   ├── base.py                 Prompt rendering, output validation, retry
│   ├── schemas.py              Pydantic output schemas; pillar types
│   ├── env.py                  Reads credentials and settings from .env
│   ├── raw_memory.py           Step event log → per-activist observations (within vision, toroidal)
│   ├── nlp_memory.py           Observations → narrative memory (self-reflection, recent events)
│   └── providers/              vllm_provider, huggingface, ollama, openai_provider, gemini, anthropic_provider
│
├── Prompts/
│   ├── ZeroShot/               system_prompt.txt, user_prompt_w_memory.txt, user_prompt_wo_memory.txt
│   └── CoT/                    same, plus a "reasoning" block (observation, strategic_intent)
│
├── Logging/                    LogConfig (all output paths) + pickle-safe SimLogger
├── Analysis/                   Log notebooks, success-probability vs. NAVCO script, figure style
├── slurm/                      Unity setup and job scripts (vLLM server + simulation)
├── docs/                       Figures used in this README
│
├── .env.example                Template for credentials and machine settings (copy to .env)
├── CITATION.cff                How to cite this code (GitHub "Cite this repository")
├── LICENSE                     MIT License
└── requirements.txt            Pinned dependencies; its header gives the vLLM GPU install line
```

## Set up from the checkout root

```bash
git clone https://github.com/mahnoor-khalid9/abm_llm_nonviolence.git
cd abm_llm_nonviolence
```

Use **CPython 3.11** with `venv` and pip. The tested interpreter is 3.11.7 on
Linux. The shell examples assume Bash. Run every command from the repository root
(the directory containing `run_cluster.py`). Use `python3.11` or substitute the path to your 3.11 interpreter.

### Install

All dependencies are in [requirements.txt](requirements.txt), pinned to the
versions used for the reported runs:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python run_cluster.py --help
```

This covers the analysis, the notebooks, and simulations with Ollama or a
closed-weight API, on any computer and without a GPU.

**To serve open-weight models yourself with vLLM** (Linux with an NVIDIA GPU;
check GPU memory against the model and quantization), add the GPU stack of
the reported runs. vLLM 0.18.0 installs PyTorch 2.10.0:

```bash
python -m pip install vllm==0.18.0 transformers==4.57.6 accelerate==1.13.0 bitsandbytes==0.49.2
```

On Unity, the [Slurm setup job](slurm/README.md) does both installs; do not
install the GPU stack on a login node.

To use the notebooks, select `.venv/bin/python` as the kernel in your notebook
editor. For a standalone browser interface, install JupyterLab with
`python -m pip install jupyterlab` and run `python -m jupyterlab` locally.
Reactivate the environment in each new shell.

### Smallest working example

Run this from the root. It creates one synthetic state CSV in a fresh directory
and passes it through the same extractor used by the success plots.

```bash
python - <<'PY'
from pathlib import Path
from tempfile import mkdtemp
from Analysis.probability_win_analysis import extract_run_data

base = Path("Analysis/outputs")
base.mkdir(parents=True, exist_ok=True)
run = Path(mkdtemp(prefix="example-", dir=base))
(run / "model_state_v1.csv").write_text(
    "resistanceSize,victory\n4,0\n10,2\n", encoding="utf-8"
)
df = extract_run_data(run, version_start=1, version_end=1, sim_population=100)
df.to_csv(run / "summary.csv", index=False)
print(f"runs={len(df)} wins={int(df.is_victory.sum())} log10_pct={df.log10_pct.iloc[0]:.1f}")
print(run / "summary.csv")
PY
```

After a one-line loading report, expect `runs=1 wins=1 log10_pct=1.0` followed by the path to
`Analysis/outputs/example-…/summary.csv`. Peak participation was 10 out of
100, so the base-10 logarithm of the percentage is 1. A fitted curve needs
multiple runs containing both wins and non-wins.

## Run a simulation

Every run goes through [run_cluster.py](run_cluster.py), on a laptop or on the
cluster. Only the LLM backend changes. The run ID is also the random seed, so
run 1 always starts from the same population.

### One run or a batch

```bash
# One run, in this process (no worker pool)
python run_cluster.py --provider <provider> --model <model> \
  --prompt_type ZeroShot --n_runs 1 --start_run 1 --max_workers 1

# A batch: runs 1-100, four at a time
python run_cluster.py --provider <provider> --model <model> \
  --prompt_type ZeroShot --n_runs 100 --start_run 1 --max_workers 4
```

| Option | Meaning | Default |
|---|---|---|
| `--n_runs`, `--start_run` | How many runs, and the first run ID (= seed) | 10, 0 |
| `--max_workers` | Runs in parallel. `1` runs sequentially in this process | 10 |
| `--prompt_type` | `ZeroShot` or `CoT` ([Prompts](Prompts/)) | CoT |
| `--max_steps` | Step limit; use 5-20 for a quick check | 200 |
| `--output_dir` | Where run folders and the batch summary go | SimulationLogs |
| `--overwrite` | Replace existing output for these run IDs | off |

Each call writes one folder per run plus a `batch_summary_<timestamp>.json`
recording the model, prompt, parameters, seeds and Git commit; a single run
gets one too. If a requested run ID already has output, the call stops before
running, so a rerun never mixes with an old run: use new IDs, a new
`--output_dir`, or `--overwrite`. Outcomes are 1 regime win, 2 resistance win
and 3 timeout (MaxSteps with no winner). See `python run_cluster.py --help`.

To watch a single run on the grid instead, open
[nonviolent_local.ipynb](nonviolent_local.ipynb) from the repository root
(`python -m pip install jupyterlab`, then `python -m jupyterlab`). Set the
backend in its first cell; `singleRunVisualize` draws the run step by step and
`batchRun` runs the same seeded batch as `run_cluster.py`.

### Choose a backend

| Backend | Use it for | Hardware | Install |
|---|---|---|---|
| [Ollama](#ollama-local-easiest) | Trying the model on your own computer | Laptop or desktop; GPU optional | requirements.txt |
| [vLLM](#vllm-the-backend-of-the-reported-runs) | Reproducing the reported runs | NVIDIA GPU, about 24 GB for 8B models | requirements.txt + [GPU stack](#install) |
| [Closed-weight API](#closed-weight-apis-openai-anthropic-gemini) | GPT, Claude or Gemini | Any computer, no GPU | requirements.txt |
| [Unity Slurm](slurm/README.md) | Full batches on the cluster | Unity GPU nodes | [Slurm setup job](slurm/README.md) |

All backends use the environment from [Install](#install).

#### Ollama (local, easiest)

Install [Ollama](https://ollama.com) 0.5 or later (needed for structured
JSON output), then:

```bash
ollama pull llama3.1:8b          # Ollama starts its server automatically
python run_cluster.py --provider ollama --model llama3.1:8b \
  --prompt_type ZeroShot --n_runs 1 --start_run 1 --max_workers 1 --max_steps 20
```

`--model` takes an Ollama tag from `ollama list` (default `llama3.1:8b`). For
a server elsewhere set `OLLAMA_BASE_URL` in `.env` (default
`http://localhost:11434`). Ollama models are 4-bit quantized by default, so
results will not exactly match the reported vLLM runs. Use Ollama to try the
model, and vLLM to reproduce the paper.

#### vLLM (the backend of the reported runs)

Install the [GPU stack](#install). Start the server in
one terminal and run the simulation in another. The name passed to `--model`
must match `--served-model-name`; the run stops if the server reports a
different model.

```bash
# Terminal 1: serve the model (a local path or a Hugging Face id)
vllm serve /path/to/Llama-3.1-8B-Instruct \
  --served-model-name Llama-3.1-8B-Instruct --port 8000 --max-model-len 4096

# Terminal 2: run once the server prints "Application startup complete"
python run_cluster.py --provider vllm --model Llama-3.1-8B-Instruct \
  --vllm_port 8000 --prompt_type ZeroShot --n_runs 1 --start_run 1 --max_workers 1
```

These are the key settings of the reported runs; the full server command is in
[run_unity_8B.slurm](slurm/run_unity_8B.slurm). Gated models such as Llama need
`HF_TOKEN` in `.env` to download. For Qwen3, thinking is off by default as in
the reported runs; add `--enable_thinking` to turn it on. vLLM batches requests from parallel runs, so `--max_workers` above
1 speeds up a batch on one GPU. The simulation only talks to the server over
HTTP on `localhost:<--vllm_port>`, so it can also run without the GPU stack
against a vLLM server on another machine through an SSH tunnel
(`ssh -L 8000:localhost:8000 <gpu-host>`).

#### Closed-weight APIs (OpenAI, Anthropic, Gemini)

Put the key in `.env` (see [Credentials](#credentials-for-inference)); never
on the command line. Keep `--max_workers 1` to stay within rate limits.

```bash
python run_cluster.py --provider openai    --model gpt-4o            --prompt_type ZeroShot --n_runs 1 --start_run 1 --max_workers 1
python run_cluster.py --provider anthropic --model claude-sonnet-5-6 --prompt_type ZeroShot --n_runs 1 --start_run 1 --max_workers 1
python run_cluster.py --provider gemini    --model gemini-2.5-flash  --prompt_type ZeroShot --n_runs 1 --start_run 1 --max_workers 1
```

| Provider | Key in `.env` | Optional |
|---|---|---|
| `openai` | `OPENAI_API_KEY` | `OPENAI_MODEL`; `OPENAI_BASE_URL` for any OpenAI-compatible endpoint |
| `anthropic` | `ANTHROPIC_API_KEY` | `ANTHROPIC_MODEL` |
| `gemini` | `GEMINI_API_KEY` (AI Studio) or `GOOGLE_CLOUD_API_KEY` (Vertex AI) | `GEMINI_MODEL` |

API calls are billed by the provider: a run makes one call per activist per
step (up to two retries on an invalid answer), up to 200 steps. Try
`--max_steps 5` first. Closed models can change behind the same name, so
record the date of your runs.

#### Unity cluster

Use the [Slurm launchers](slurm/README.md), which start vLLM on the GPU node
and run the batch. Set `N_RUNS=1` for a single run.

### Rule-based baselines and running from Python

`--pillar_strat` selects the activist strategy: `0` random, `1` nearest pillar,
`2` weakest pillar (the baseline's rules, no LLM calls), `3` LLM-guided
(default) and `4` LLM-guided with extended vision. The same runs can be
started from Python:

```python
from Logging.log_config import LogConfig
from run_simulation import RunOrchestrator, BASE_PARAMS

cfg  = LogConfig(provider="ollama", prompt_type="ZeroShot", memory="stateful",
                 vision="vision-4", base_dir="SimulationLogs")
orch = RunOrchestrator(base_config=cfg, params={**BASE_PARAMS, "PillarProxStrat": 3},
                       llm_kwargs={"model": "llama3.1:8b", "temperature": 0.0},
                       max_workers=1, start_run_id=1)
orch.run(n_runs=2)
```

`LogConfig.provider` selects the LLM backend and is also part of the output path.

## Credentials for inference

Skip this section for saved runs. On each machine, create a private file from
[.env.example](.env.example) only if one does not already exist.

```bash
if [ ! -e .env ]; then install -m 600 .env.example .env; fi
chmod 600 .env
```

Edit `.env` privately. Use one literal `KEY=value` per line, without `export`,
inline comments or shell expressions. Leave unused fields empty. All secrets
and machine-specific settings live there; nothing confidential is stored in
code, notebooks or job scripts:

- `HF_TOKEN` for gated Hugging Face downloads.
- Closed-weight APIs: `OPENAI_API_KEY`, `GOOGLE_CLOUD_API_KEY` or
  `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`. Fill only the ones you use, then run
  e.g. `python run_cluster.py --provider openai --model gpt-4o --max_workers 1`.
  See the [provider table](LLM/README.md#providers-and-credentials).
- Cluster paths for the Slurm scripts: `WORK_DIR`, `VENV_PATH`, and an
  optional `NOTIFY_EMAIL` for job e-mails.

- **Python (any OS).** `run_cluster.py` and every provider read `.env`
  automatically via [LLM/env.py](LLM/env.py). Variables already set in the
  environment take precedence.
- **Unity Slurm.** Create the file in the shared checkout visible to compute
  nodes. The setup and simulation scripts source the helper themselves.
  Submit from the root. Nonempty inherited variables take precedence, so
  clear stale overrides before submission. Never put tokens in job scripts,
  notebook cells or command arguments.

## Output

Each configuration writes to `<output_dir>/<provider>/<prompt_type>/<memory>/<vision>/`:

- `batch_summary_*.json`: outcome, number of steps and duration of each run, plus the model, prompt, parameters, seeds and Git commit
- `AgentsLogging/simulation_log/…/step_<n>.txt`: every agent event per step, including each LLM decision
- `AgentsLogging/memory_log/{raw_json,nlp_json}/…`: parsed observations and the narrative memory sent to the LLM
- `ModelLogging/…/model_simulation_log_v<run>.txt`: model state per step (legitimacy, counts, defected institutions, grievance split)

## Reproduce the manuscript analysis

**Data access needs author confirmation.** No public dataset identifier or
approved figure-to-run manifest is included. Request the raw or structured
logs, matching batch summaries, included run IDs, checkpoint and prompt
revisions, and historical baseline source from the study authors. The
[analysis guide](Analysis/README.md) lists the Unity archive locations,
expected directory tree and a verified sample input.

1. Stage the approved runs. Use the model and agent parser cells if the
   archive contains raw logs.
2. Match configurations before plotting. The current success analysis selects
   Gemini 2.5 Flash, Llama 3.1 8B and Qwen3 8B with `ZeroShot`, plus Llama
   3.1 8B with `CoT`. Agent plots also include two larger models. Paths use
   `stateful/vision-4`. The [prompt guide](LLM/README.md) identifies the
   templates actually selected by the code. These defaults alone cannot
   establish which revision produced a particular manuscript result.
3. Follow the [figure and table recipe](Analysis/README.md#regenerate-model-figures-and-tables)
   and reconcile counts with the batch summaries before interpreting results.

Never commit `.env`, job logs, simulation output or virtual environments;
[.gitignore](.gitignore) excludes them.

## Extending

- **Another LLM:** subclass `BaseProvider`, implement `_call_api()`, and register it in `build_provider()` ([LLM/README.md](LLM/README.md)). Hosted models that speak the OpenAI API need no new code: set `OPENAI_BASE_URL` in `.env` and use `--provider openai`.
- **Another prompting method:** add a folder under `Prompts/`, add a matching output schema, and pass its name as `prompt_type`.
- **Another persona or leadership style:** edit the role and persona sections of the system prompt. The rest of the pipeline stays the same.
- **More reasoning agents:** the same context and memory layers can be reused to make pillars or police LLM-driven, so the regime side also reasons.

## Citing and license

To cite this code, use the "Cite this repository" button on GitHub, which reads
[CITATION.cff](CITATION.cff). The code is released under the [MIT License](LICENSE).

## References

- Chenoweth, E., Hocking, A., & Marks, Z. (2022). A dynamic model of nonviolent resistance strategy. *PLOS ONE*, 17(7): e0269976.
- Chenoweth, E., & Stephan, M. J. (2011). *Why Civil Resistance Works.* Columbia University Press.
- Chenoweth, E., & Shay, C. W. (2019). NAVCO 1.2 Dataset. Harvard Dataverse.
- Swarthmore College. Global Nonviolent Action Database. https://nvdatabase.swarthmore.edu/
- Sharp, G. (1973). *The Politics of Nonviolent Action.* Porter Sargent.
- CANVAS (2007). *CANVAS Core Curriculum: A Guide to Effective Nonviolent Struggle.*
