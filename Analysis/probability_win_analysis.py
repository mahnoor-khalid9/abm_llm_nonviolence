"""
probability_win_analysis.py — success curves, summary table and error metrics.

Reads the structured per-run model logs (one CSV per run):

    <SIMULATION_LOGS>/<condition>/<prompt>/stateful/vision-4/
        ModelLogging/structured/ModelLogs/model_state_v<N>.csv

with columns including ``resistanceSize`` and ``victory``. For each run:

  * peak participation = max(resistanceSize) over all steps, as a percentage
    of SIM_POPULATION, on a log10 scale;
  * success = 1 if any step has victory == 2 (resistance win), else 0.
    Regime wins (1) and timeouts (3, MaxSteps reached) both count as 0.

P(success | log10 participation) is fitted by maximum-likelihood logistic
regression. 95% confidence bands use the delta method on the logit scale with
the inverse Fisher information as the parameter covariance.

Outputs go to OUTPUT_DIR (default ``Analysis/outputs``). Run as a script to
produce every figure and table:

    MPLBACKEND=Agg python Analysis/probability_win_analysis.py

Set SIMULATION_LOGS to point at a staged copy of the logs, for example
``SIMULATION_LOGS=$WORK_DIR/SimulationLogs``.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── Configuration ─────────────────────────────────────────────────────────────

PROJECT_ROOT    = Path(__file__).resolve().parents[1]
SIMULATION_LOGS = Path(os.environ.get("SIMULATION_LOGS", PROJECT_ROOT / "SimulationLogs"))
OUTPUT_DIR      = Path(os.environ.get("ANALYSIS_OUTPUT_DIR", PROJECT_ROOT / "Analysis" / "outputs"))

# Denominator for the participation percentage. NOTE: with the default
# parameters (40x40 grid) the model creates 1,120 citizens + 13 activists
# = 1,133 potential participants (1,221 agents including 64 police and 24
# pillars). 1,217 is the value used for the reported figures; confirm it
# before publication.
SIM_POPULATION = 1217
VERSION_START  = 1
VERSION_END    = 100

X_RANGE = np.linspace(-1, 1.5, 1000)   # log10(% participation) axis


def _model_logs(condition: str, prompt: str) -> Path:
    return (SIMULATION_LOGS / condition / prompt / "stateful" / "vision-4"
            / "ModelLogging" / "structured" / "ModelLogs")


# Conditions in the success analysis. Qwen3 ran with enable_thinking=False,
# so it is labelled without "Internal Reasoning". Gemini ran with dynamic
# thinking (thinking_budget=-1).
CONFIGS = [
    {"label": "Gemini-2.5-Flash | ZeroShot | Internal Reasoning",
     "csv_dir": _model_logs("gemini-2.5-flash", "ZeroShot")},
    {"label": "Llama3.1-8B-Instruct | ZeroShot",
     "csv_dir": _model_logs("llama3.1-8B-Instruct_ZeroShot", "ZeroShot")},
    {"label": "Llama3.1-8B-Instruct | CoT",
     "csv_dir": _model_logs("llama3.1-8B-Instruct_CoT", "CoT")},
    {"label": "Qwen3-8B | ZeroShot",
     "csv_dir": _model_logs("qwen3-8B_ZeroShot", "ZeroShot")},
]
# Optional larger models (uncomment to include):
#   {"label": "Llama3.1-70B-Instruct-AWQ | ZeroShot",
#    "csv_dir": _model_logs("llama-3.1-70B-Instruct-AWQ-INT4_ZeroShot", "ZeroShot")},
#   {"label": "Qwen2.5-32B-Instruct-AWQ | ZeroShot",
#    "csv_dir": _model_logs("Qwen2.5-32B-Instruct-AWQ_ZeroShot", "ZeroShot")},

SIM_COLORS  = ["#1565C0", "#E53935", "#43A047", "#CC00CC", "#FF8C00", "#008080"]
SIM_MARKERS = ["o", "s", "^", "D", "v", "P"]


# ── Historical reference curve ────────────────────────────────────────────────
# Fixed reference curve logit(P) = 0.6 + 0.6 * x (x = log10 % participation):
#   x=-1 → 50%,  x=0 → 65%,  x=1 → 77%,  x=1.5 → 83%.
# Only point coefficients are used, so no confidence interval is reported for
# it. Cite the source of the coefficients in the manuscript.
NAVCO_INTERCEPT = 0.6
NAVCO_SLOPE     = 0.6


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def compute_navco_baseline(x_range: np.ndarray = X_RANGE) -> np.ndarray:
    """Historical reference P(success) over x_range, in percent."""
    return sigmoid(NAVCO_INTERCEPT + NAVCO_SLOPE * x_range) * 100


# ── Per-run data extraction ───────────────────────────────────────────────────

def extract_run_data(
    csv_dir: Path,
    version_start: int = VERSION_START,
    version_end:   int = VERSION_END,
    sim_population: int = SIM_POPULATION,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    One row per run found in csv_dir:
        version, max_res, pct, log10_pct, is_victory (0/1)
    Runs that are missing, unreadable or never had participation are skipped
    and reported.
    """
    csv_dir = Path(csv_dir)
    rows, missing, skipped = [], [], []

    for v in range(version_start, version_end + 1):
        csv_path = csv_dir / f"model_state_v{v}.csv"
        if not csv_path.exists():
            missing.append(v)
            continue
        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            print(f"  [WARN] Could not read {csv_path.name}: {exc}")
            skipped.append(v)
            continue
        if df.empty:
            skipped.append(v)
            continue

        if "resistanceSize" in df.columns:
            max_res = df["resistanceSize"].max()
        else:
            # Fallback: sum of separate peaks (may overstate simultaneous size)
            max_res = (
                df.get("protestingCitizen",   pd.Series([0])).fillna(0).max()
                + df.get("protestingActivists", pd.Series([0])).fillna(0).max()
            )
        if max_res <= 0:
            skipped.append(v)
            continue

        pct = max_res / sim_population * 100
        is_victory = int("victory" in df.columns and df["victory"].max() == 2)
        rows.append({
            "version":    v,
            "max_res":    int(max_res),
            "pct":        round(pct, 4),
            "log10_pct":  round(float(np.log10(pct)), 4),
            "is_victory": is_victory,
        })

    result = pd.DataFrame(rows, columns=["version", "max_res", "pct", "log10_pct", "is_victory"])
    if verbose:
        msg = f"  {csv_dir}: loaded {len(result)} runs"
        if not result.empty:
            msg += (f" | wins {int(result['is_victory'].sum())}"
                    f" | log10_pct [{result['log10_pct'].min():.2f}, {result['log10_pct'].max():.2f}]")
        if missing:
            msg += f" | missing {len(missing)}"
        if skipped:
            msg += f" | skipped {len(skipped)} {skipped[:10]}"
        print(msg)
    return result


# ── Logistic fit with delta-method CI ─────────────────────────────────────────

class LogitFit(NamedTuple):
    beta: np.ndarray        # [intercept, slope]
    cov:  np.ndarray        # 2x2 covariance of beta
    n:    int
    converged: bool


def fit_logistic(
    x: np.ndarray,
    y: np.ndarray,
    legacy_l2: bool = False,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> LogitFit:
    """
    Logistic regression of y on [1, x] by Newton-Raphson.

    legacy_l2=False (default): unpenalized maximum likelihood.
    legacy_l2=True: adds the L2 penalty 0.5*slope^2 that
    sklearn.linear_model.LogisticRegression() applies by default (C=1,
    intercept unpenalized). Use it only to reproduce earlier numbers.

    Raises ValueError when the outcome is all 0 or all 1. Emits a warning when
    the data are (quasi-)separated and the MLE does not exist.
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if len(np.unique(y)) < 2:
        raise ValueError("need both wins and non-wins to fit a logistic curve")

    X = np.column_stack([np.ones_like(x), x])
    penalty = np.diag([0.0, 1.0]) if legacy_l2 else np.zeros((2, 2))
    beta = np.zeros(2)
    converged = False
    for _ in range(max_iter):
        p = sigmoid(X @ beta)
        w = p * (1 - p)
        grad = X.T @ (y - p) - penalty @ beta
        hess = (X * w[:, None]).T @ X + penalty
        step = np.linalg.solve(hess, grad)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            converged = True
            break

    p = sigmoid(X @ beta)
    info = (X * (p * (1 - p))[:, None]).T @ X + penalty
    cov = np.linalg.inv(info)
    if not converged or np.abs(beta[1]) > 50:
        print("  [WARN] logistic fit did not converge (perfect or quasi-separation); "
              "coefficients and CIs are unreliable.")
    return LogitFit(beta=beta, cov=cov, n=len(y), converged=converged)


def predict_with_ci(fit: LogitFit, x_range: np.ndarray = X_RANGE, z: float = 1.959964):
    """Fitted P(success) and pointwise 95% CI over x_range, all in percent."""
    Xr = np.column_stack([np.ones_like(x_range), x_range])
    eta = Xr @ fit.beta
    se = np.sqrt(np.einsum("ij,jk,ik->i", Xr, fit.cov, Xr))
    return sigmoid(eta) * 100, sigmoid(eta - z * se) * 100, sigmoid(eta + z * se) * 100


def _load_and_fit(cfg: dict, version_start: int, version_end: int,
                  sim_population: int, legacy_l2: bool):
    sim_df = extract_run_data(cfg["csv_dir"], version_start, version_end, sim_population)
    if sim_df.empty or sim_df["is_victory"].nunique() < 2:
        print(f"  [SKIP] {cfg['label']}: need both wins and non-wins for a logistic fit.")
        return sim_df, None
    fit = fit_logistic(sim_df["log10_pct"].values, sim_df["is_victory"].values, legacy_l2)
    return sim_df, fit


def _slug(label: str) -> str:
    return "".join(c if c.isalnum() or c in "-." else "_" for c in label).strip("_")


def _save_figure(fig, output_dir: Path, stem: str) -> Path:
    pdf = output_dir / f"{stem}.pdf"
    fig.savefig(pdf, dpi=1200, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.tif", dpi=1200, bbox_inches="tight",
                format="tiff", pil_kwargs={"compression": "tiff_lzw"})
    print(f"  Saved: {pdf} (+ .tif)")
    return pdf


# ── Figure: success curves vs historical ──────────────────────────────────────

def plot_success_curves_vs_historical(
    output_dir:     Path = OUTPUT_DIR,
    sim_population: int  = SIM_POPULATION,
    version_start:  int  = VERSION_START,
    version_end:    int  = VERSION_END,
    show_ci:        bool = False,
    legacy_l2:      bool = False,
) -> None:
    """P(success) vs log10(peak participation %) for each config and the reference."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots()
    ax.plot(X_RANGE, compute_navco_baseline(X_RANGE), color="black", linewidth=2.8,
            linestyle="-", zorder=10, label="Historical Data (NAVCO)", alpha=0.9)

    for cfg, color in zip(CONFIGS, SIM_COLORS):
        sim_df, fit = _load_and_fit(cfg, version_start, version_end, sim_population, legacy_l2)
        sim_df.to_csv(output_dir / f"runs_{_slug(cfg['label'])}.csv", index=False)
        if fit is None:
            continue
        y, lo, hi = predict_with_ci(fit)
        ax.plot(X_RANGE, y, color=color, linewidth=2.2, linestyle="-",
                zorder=5, label=cfg["label"], alpha=0.85)
        if show_ci:
            ax.plot(X_RANGE, lo, color=color, linestyle="--", linewidth=1.2, alpha=0.6)
            ax.plot(X_RANGE, hi, color=color, linestyle="--", linewidth=1.2, alpha=0.6)

    ax.axhline(50, color="gray", linestyle=":", alpha=0.4, linewidth=1.2)
    ax.set_xlim(X_RANGE[0], X_RANGE[-1])
    ax.set_ylim(-2, 105)
    ax.set_xlabel("Peak Participation  log10(%)", labelpad=6)
    ax.set_ylabel("Probability of Success (%)", labelpad=6)
    ax.set_yticks(range(0, 101, 10))
    ax.yaxis.grid(True, linestyle="--", alpha=0.2)
    ax.legend(loc="lower right", framealpha=0.95, ncol=1)

    _save_figure(fig, output_dir, "success_curves_with_ci" if show_ci else "success_curves")
    plt.show()
    plt.close(fig)


# ── Table: success summary ────────────────────────────────────────────────────

def fit_and_summarise(cfg: dict, version_start: int = VERSION_START,
                      version_end: int = VERSION_END,
                      sim_population: int = SIM_POPULATION,
                      legacy_l2: bool = False) -> dict:
    """Win counts and the min/max fitted P(success) over X_RANGE with 95% CI."""
    sim_df, fit = _load_and_fit(cfg, version_start, version_end, sim_population, legacy_l2)
    n = len(sim_df)
    n_wins = int(sim_df["is_victory"].sum()) if n else 0
    row = {
        "Model":        cfg["label"],
        "N Runs":       n,
        "Victories":    n_wins,
        "Win Rate (%)": round(n_wins / n * 100, 1) if n else float("nan"),
        "P(min) (%)":   float("nan"), "P(min) 95% CI": "---",
        "P(max) (%)":   float("nan"), "P(max) 95% CI": "---",
        "Intercept":    float("nan"), "Slope": float("nan"), "Slope SE": float("nan"),
    }
    if fit is None:
        return row
    y, lo, hi = predict_with_ci(fit)
    i_min, i_max = int(np.argmin(y)), int(np.argmax(y))
    row.update({
        "P(min) (%)":    round(y[i_min], 1),
        "P(min) 95% CI": f"[{lo[i_min]:.1f}, {hi[i_min]:.1f}]",
        "P(max) (%)":    round(y[i_max], 1),
        "P(max) 95% CI": f"[{lo[i_max]:.1f}, {hi[i_max]:.1f}]",
        "Intercept":     round(float(fit.beta[0]), 3),
        "Slope":         round(float(fit.beta[1]), 3),
        "Slope SE":      round(float(np.sqrt(fit.cov[1, 1])), 3),
    })
    return row


def navco_row() -> dict:
    y = compute_navco_baseline(X_RANGE)
    return {
        "Model": "Historical (NAVCO)", "N Runs": "---", "Victories": "---",
        "Win Rate (%)": "---",
        "P(min) (%)": round(float(y.min()), 1), "P(min) 95% CI": "---",
        "P(max) (%)": round(float(y.max()), 1), "P(max) 95% CI": "---",
        "Intercept": NAVCO_INTERCEPT, "Slope": NAVCO_SLOPE, "Slope SE": "---",
    }


def plot_success_curves_vs_historical_table(
    output_dir: Path = OUTPUT_DIR,
    version_start: int = VERSION_START,
    version_end: int = VERSION_END,
    sim_population: int = SIM_POPULATION,
    legacy_l2: bool = False,
) -> pd.DataFrame:
    """Build the success summary table and export CSV + LaTeX to output_dir."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = [navco_row()]
    for cfg in CONFIGS:
        print(f"Processing: {cfg['label']}")
        rows.append(fit_and_summarise(cfg, version_start, version_end, sim_population, legacy_l2))
    summary_df = pd.DataFrame(rows)

    with pd.option_context("display.max_columns", None, "display.width", 200):
        print("\n" + "=" * 90 + "\n" + summary_df.to_string(index=False) + "\n" + "=" * 90)

    summary_df.to_csv(output_dir / "table_success_summary.csv", index=False)

    def cell(pct, ci):
        if str(pct) == "nan":
            return "---"
        if ci == "---":
            return rf"{pct}\%"
        lo_hi = ci.strip("[]").replace(",", r",\,")
        return rf"{pct}\% {{\scriptsize [{lo_hi}]}}"

    lines = [
        r"% Auto-generated by Analysis/probability_win_analysis.py",
        r"% Requires: booktabs",
        r"\begin{table}[ht]",
        r"  \centering",
        r"  \renewcommand{\arraystretch}{1.25}",
        r"  \begin{tabular}{l r r r l l}",
        r"    \toprule",
        r"    \textbf{Model} & \textbf{$N$} & \textbf{Wins} & \textbf{Win\,\%}"
        r" & \textbf{$\hat{P}_{\min}$ [\,95\%\,CI\,]}"
        r" & \textbf{$\hat{P}_{\max}$ [\,95\%\,CI\,]} \\",
        r"    \midrule",
    ]
    for _, r in summary_df.iterrows():
        model = r["Model"].replace("|", r"\textbar{}")
        wr = "---" if str(r["Win Rate (%)"]) in ("---", "nan") else rf"{r['Win Rate (%)']}\%"
        lines.append(
            rf"    {model} & {r['N Runs']} & {r['Victories']} & {wr}"
            rf" & {cell(r['P(min) (%)'], r['P(min) 95% CI'])}"
            rf" & {cell(r['P(max) (%)'], r['P(max) 95% CI'])} \\"
        )
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"  \caption{Logistic success-curve fits for each LLM configuration and the",
        r"    historical reference curve. $N$: simulation runs. Wins: runs where the",
        r"    resistance succeeded (victory\,=\,2); regime wins and timeouts count as",
        r"    non-success. $\hat{P}_{\min}$, $\hat{P}_{\max}$: lowest and highest",
        r"    fitted probability of success over $\log_{10}(\%) \in [-1,\,1.5]$, with",
        r"    pointwise 95\% confidence intervals from the delta method on the logit",
        r"    scale (maximum-likelihood fit).}",
        r"  \label{tab:success_summary}",
        r"\end{table}",
    ]
    tex = output_dir / "table_success_summary.tex"
    tex.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  Saved: {output_dir / 'table_success_summary.csv'} and {tex}")
    return summary_df


# ── Error metrics vs historical ───────────────────────────────────────────────

def compute_model_curve(cfg: dict, x_range: np.ndarray = X_RANGE,
                        version_start: int = VERSION_START,
                        version_end: int = VERSION_END,
                        sim_population: int = SIM_POPULATION,
                        legacy_l2: bool = False) -> np.ndarray | None:
    """Fitted P(success) curve (percent) for a config, or None if it cannot be fitted."""
    _, fit = _load_and_fit(cfg, version_start, version_end, sim_population, legacy_l2)
    if fit is None:
        return None
    return predict_with_ci(fit, x_range)[0]


_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def compute_error_metrics(y_model: np.ndarray, y_navco: np.ndarray,
                          x_range: np.ndarray) -> dict:
    """Pointwise differences between a model curve and the reference (percent)."""
    diff = y_model - y_navco
    abs_diff = np.abs(diff)
    x_span = x_range[-1] - x_range[0]
    return {
        "MAE (%)":        round(float(np.mean(abs_diff)), 2),
        "RMSE (%)":       round(float(np.sqrt(np.mean(diff ** 2))), 2),
        "Max Error (%)":  round(float(np.max(abs_diff)), 2),
        "Max Error at x": round(float(x_range[np.argmax(abs_diff)]), 3),
        "AUC Diff (%)":   round(float(_trapezoid(diff, x_range) / x_span), 2),  # +ve = above reference
        "Bias (%)":       round(float(np.mean(diff)), 2),
    }


def plot_error_metrics_table(x_range: np.ndarray = X_RANGE,
                             output_dir: Path = OUTPUT_DIR,
                             legacy_l2: bool = False) -> pd.DataFrame:
    """Error metrics for all CONFIGS vs the reference curve; exports CSV + LaTeX."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    y_navco = compute_navco_baseline(x_range)

    keys = ["MAE (%)", "RMSE (%)", "Max Error (%)", "Max Error at x", "AUC Diff (%)", "Bias (%)"]
    rows = []
    for cfg in CONFIGS:
        print(f"Computing errors: {cfg['label']}")
        y_model = compute_model_curve(cfg, x_range, legacy_l2=legacy_l2)
        if y_model is None:
            rows.append({"Model": cfg["label"], **{k: float("nan") for k in keys}})
        else:
            rows.append({"Model": cfg["label"], **compute_error_metrics(y_model, y_navco, x_range)})
    error_df = pd.DataFrame(rows)

    with pd.option_context("display.max_columns", None, "display.width", 200):
        print("\n" + "=" * 100 + "\nERROR METRICS vs HISTORICAL REFERENCE\n" + "=" * 100)
        print(error_df.to_string(index=False))
    print("  MAE/RMSE: lower = closer to reference. Bias/AUC Diff > 0: model predicts higher success.")

    error_df.to_csv(output_dir / "table_error_metrics.csv", index=False)

    def fmt(v):
        return "---" if str(v) == "nan" else f"{v:.2f}"

    lines = [
        r"% Auto-generated by Analysis/probability_win_analysis.py",
        r"\begin{table}[ht]",
        r"  \centering",
        r"  \renewcommand{\arraystretch}{1.25}",
        r"  \begin{tabular}{l r r r r r r}",
        r"    \toprule",
        r"    \textbf{Model} & \textbf{MAE} & \textbf{RMSE} & \textbf{Max Err.}"
        r" & \textbf{at $x$} & \textbf{AUC Diff} & \textbf{Bias} \\",
        r"    \midrule",
    ]
    for _, r in error_df.iterrows():
        model = r["Model"].replace("|", r"\textbar{}")
        lines.append(
            rf"    {model} & {fmt(r['MAE (%)'])}\% & {fmt(r['RMSE (%)'])}\%"
            rf" & {fmt(r['Max Error (%)'])}\% & {fmt(r['Max Error at x'])}"
            rf" & {fmt(r['AUC Diff (%)'])}\% & {fmt(r['Bias (%)'])}\% \\"
        )
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"  \caption{Differences between each configuration's fitted success curve and",
        r"    the historical reference curve, computed pointwise over",
        r"    $\log_{10}(\%) \in [-1,\,1.5]$. Positive bias: the model predicts a",
        r"    higher probability of success than the reference.}",
        r"  \label{tab:error_metrics}",
        r"\end{table}",
    ]
    tex = output_dir / "table_error_metrics.tex"
    tex.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  Saved: {output_dir / 'table_error_metrics.csv'} and {tex}")
    return error_df


def plot_error_curves(x_range: np.ndarray = X_RANGE, output_dir: Path = OUTPUT_DIR,
                      legacy_l2: bool = False) -> None:
    """Absolute deviation of each model curve from the reference across x."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    y_navco = compute_navco_baseline(x_range)

    fig, ax = plt.subplots()
    ax.axhline(0, color="black", linestyle="--", linewidth=1, alpha=0.4)
    for cfg, color in zip(CONFIGS, SIM_COLORS):
        y_model = compute_model_curve(cfg, x_range, legacy_l2=legacy_l2)
        if y_model is not None:
            ax.plot(x_range, np.abs(y_model - y_navco), color=color, linewidth=2, label=cfg["label"])
    ax.set_xlabel("Peak Participation log10(%)", labelpad=6)
    ax.set_ylabel("Absolute Deviation from NAVCO (%)", labelpad=6)
    ax.legend(loc="upper left", framealpha=0.9)
    ax.yaxis.grid(True, linestyle="--", alpha=0.2)
    _save_figure(fig, output_dir, "error_curves")
    plt.show()
    plt.close(fig)


def main() -> None:
    print(f"Logs:    {SIMULATION_LOGS}\nOutputs: {OUTPUT_DIR}")
    plot_success_curves_vs_historical()
    plot_success_curves_vs_historical(show_ci=True)
    plot_success_curves_vs_historical_table()
    plot_error_metrics_table()
    plot_error_curves()


if __name__ == "__main__":
    main()
