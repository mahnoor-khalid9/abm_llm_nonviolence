"""Agent figure settings reconstructed from agent_logs.ipynb.

The saved CONFIGS output supplies the model labels and paths. The standalone
plots supply the palettes, step limit and smoothing. Check styling against the
original figures before publication.
"""
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1] / "SimulationLogs"
_MODELS = [
    ("Gemini-2.5-Flash", "ZS", "gemini-2.5-flash"),
    ("Llama-3.1-8B", "ZS", "llama3.1-8B-Instruct_ZeroShot"),
    ("Llama-3.1-8B", "CoT", "llama3.1-8B-Instruct_CoT"),
    ("Llama-3.1-70B", "ZS", "llama-3.1-70B-Instruct-AWQ-INT4_ZeroShot"),
    ("Qwen3-8B", "ZS", "qwen3-8B_ZeroShot"),  # ran with enable_thinking=False
    ("Qwen2.5-32B", "ZS", "Qwen2.5-32B-Instruct-AWQ_ZeroShot"),
]


def _config(short, technique, directory):
    prompt = "CoT" if technique == "CoT" else "ZeroShot"
    suffix = " - Internal Reasoning" if technique == "ZS-IR" else ""
    return {
        "label": f"{short} | {prompt}{suffix}",
        "short": short,
        "technique": technique,
        "log_base": _ROOT / directory / prompt / "stateful" / "vision-4"
        / "AgentsLogging" / "simulation_log",
    }


CONFIGS = [_config(*model) for model in _MODELS]
MAX_STEPS = 200
SMOOTH_SIGMA = 5
TARGET_COLORS = ["#A6CEE3", "#B2DF8A", "#FB9A99", "#FDBF6F"]
MODEL_COLORS = ["#2166AC", "#B2182B", "#4DAC26", "#E66101", "#542788", "#01665E"]
LINESTYLES = {"ZS": "-", "CoT": "--", "ZS-IR": ":"}


def style_ax(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="out")
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
