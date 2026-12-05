"""Colours, markers and matplotlib settings shared by the figures. Each model keeps one colour and marker."""

from __future__ import annotations

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
REF = INK2

MODEL_COLOR = {
    "gemini-3.8-flash": "#0072B2",
    "gemini-2.5-flash": "#D55E00",
    "qwen3.5:9b": "#009E73",
    "gemma3:latest": "#E69F00",
    "gemma4:latest": "#CC79A7",
    "gemini-2.5-flash-lite": "#56B4E9",
    "claude-opus-5-5": "#802765",
    "gpt-5.4-mini": "#7A4800",
}
MODEL_MARKER = {
    "gemini-3.8-flash": "o",
    "gemini-2.5-flash": "s",
    "qwen3.5:9b": "^",
    "gemma3:latest": "D",
    "gemma4:latest": "v",
    "gemini-2.5-flash-lite": "P",
    "claude-opus-5-5": "X",
    "gpt-5.4-mini": "p",
}
LOCAL = {"qwen3.5:9b", "gemma3:latest", "gemma4:latest"}
LABEL = {
    "en": {
        "gemini-3.8-flash": "Gemini 3.8 Flash",
        "gemini-2.5-flash": "Gemini 2.5 Flash",
        "qwen3.5:9b": "Qwen 3.5 9B",
        "gemma3:latest": "Gemma 3 4B",
        "gemma4:latest": "Gemma 4 8B",
        "gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite",
        "gemini-3.5-flash-lite@8k": "Gemini 3.5 Flash-Lite",
        "claude-opus-5-5": "Claude Opus 5.5",
        "gpt-5.4-mini": "GPT-5.4 mini",
    },
}
FIG_MODELS = [
    "gemini-3.8-flash",
    "gemini-2.5-flash",
    "claude-opus-5-5",
    "gpt-5.4-mini",
    "qwen3.5:9b",
    "gemma3:latest",
    "gemma4:latest",
]


def color(m: str) -> str:
    """Colour of a model."""
    return MODEL_COLOR.get(m, INK2)


def marker(m: str) -> str:
    """Marker of a model."""
    return MODEL_MARKER.get(m, "o")


def linestyle(m: str) -> str:
    """Solid for cloud models, dashed for local models."""
    return "--" if m in LOCAL else "-"


def style():
    """matplotlib configured for figures drawn at their final size."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7,
            "axes.titlesize": 7.5,
            "axes.labelsize": 7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "axes.edgecolor": INK2,
            "axes.labelcolor": INK,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.titlecolor": INK,
            "text.color": INK,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "lines.linewidth": 1.4,
            "lines.markersize": 4,
            "legend.frameon": False,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
        }
    )
    return plt


def decimal(lang: str):
    """Tick formatter."""

    def f(x, _pos=None):
        s = f"{x:g}"
        return s.replace(".", ",") if lang == "tr" else s

    return f
