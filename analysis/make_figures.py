"""Figures of the paper: portion compression (Fig. 2) and label budget (Fig. 3).

Run after evaluate.py, which writes the calibration tables read here.

Usage: python3 make_figures.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import evaluate as E
import evaluate_x as X
import figstyle as S
from common import FIG_DIR

assert E.VIEW == "raw", "the figures use the default view"
N_BINS = 8
TXT = {
    "en": {
        "a1": "(a) Nutrition5k: across dishes",
        "b1": "(b) FPB: same dish, three portions",
        "xa": "True mass (g)",
        "ya": "Predicted mass (g)",
        "xb": "True portion (relative to small)",
        "yb": "Predicted (relative to small)",
        "diag": "y = x (ideal)",
        "lv": ("Small", "Medium", "Large"),
        "a2": "(a) Gemini 2.5 Flash: test MAE",
        "b2": "(b) All calibrated models",
        "xn": "Labelled calibration dishes, n",
        "yn": "Test MAE (kcal)",
        "yr": "95th-pct MAE / full-set MAE",
        "med": "median (500 draws)",
        "band": "5–95% range",
        "uncal": "uncalibrated",
        "full": "full set",
        "crit": "criterion 1.05",
    },
}


def n5k_bins(models: list[str]) -> dict[str, pd.DataFrame]:
    """Median true and predicted mass per true-mass bin, for each model."""
    mv = E.main_view(E.load())
    ts = {m: E._log_ratios(mv[(mv["model"] == m) & mv["published"]]) for m in models}
    allx = pd.concat([t["gt_mass_g"] for t in ts.values()])
    edges = np.quantile(allx, np.linspace(0, 1, N_BINS + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    out = {}
    for m, t in ts.items():
        if t.empty:
            continue
        b = pd.cut(t["gt_mass_g"], edges, labels=False)
        g = t.groupby(b).agg(
            x=("gt_mass_g", "median"), y=("mass_g", "median"), n=("mass_g", "size")
        )
        g.attrs["beta"] = float(np.polyfit(np.log(t["gt_mass_g"]), np.log(t["mass_g"]), 1)[0])
        out[m] = g
    return out


def fpb_levels(models: list[str]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Median predicted and true portion ratios relative to the small portion, over foods."""
    df = X.load_x("fpb")
    p = df[(df["repeat"] == 0) & df["published"] & (df["mass_g"] > 0)].copy()
    p["lx"], p["ly"] = np.log(p["gt_mass_g"]), np.log(p["mass_g"])
    true, pred = None, {}
    for m in models:
        q = p[p["model"] == m]
        lv = q.groupby(["group", "level"])[["ly", "lx"]].mean().unstack("level").dropna()
        if len(lv) < 5:
            continue
        py, ty = lv["ly"], lv["lx"]
        pred[m] = np.array(
            [1.0] + [float(np.exp((py[k] - py["small"]).median())) for k in ("average", "big")]
        )
        tr = np.array(
            [1.0] + [float(np.exp((ty[k] - ty["small"]).median())) for k in ("average", "big")]
        )
        true = tr if true is None else true
    return pred, true


def _log_axis(ax, which: str, ticks, lang: str):
    """Log axis with fixed ticks."""
    import matplotlib.ticker as mt

    getattr(ax, f"set_{which}scale")("log")
    axis = ax.xaxis if which == "x" else ax.yaxis
    axis.set_major_locator(mt.FixedLocator(ticks))
    axis.set_major_formatter(mt.FuncFormatter(S.decimal(lang)))
    axis.set_minor_locator(mt.NullLocator())


def fig_compression(bins: dict, fpb: tuple, lang: str) -> None:
    """Fig. 2: (a) predicted against true mass on Nutrition5k, (b) portion ratios on FPB."""
    plt = S.style()
    T = TXT[lang]
    fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 1.8))
    lo, hi = 30, 1100
    a.plot([lo, hi], [lo, hi], color=S.REF, lw=0.9, ls=(0, (4, 3)), zorder=1)
    for m in S.FIG_MODELS:
        if m not in bins:
            continue
        g = bins[m]
        a.plot(
            g["x"],
            g["y"],
            color=S.color(m),
            ls=S.linestyle(m),
            marker=S.marker(m),
            ms=3.2,
            mec="white",
            mew=0.5,
            zorder=3,
        )
    _log_axis(a, "x", [50, 100, 200, 500, 1000], lang)
    _log_axis(a, "y", [50, 100, 200, 500, 1000], lang)
    a.set_xlim(lo, hi)
    a.set_ylim(lo, hi)
    a.set_xlabel(T["xa"])
    a.set_ylabel(T["ya"])
    a.set_title(T["a1"], loc="left")
    pred, true = fpb
    b.plot([0.9, 3.3], [0.9, 3.3], color=S.REF, lw=0.9, ls=(0, (4, 3)), zorder=1)
    for m in S.FIG_MODELS:
        if m not in pred:
            continue
        b.plot(
            true,
            pred[m],
            color=S.color(m),
            ls=S.linestyle(m),
            marker=S.marker(m),
            ms=3.6,
            mec="white",
            mew=0.5,
            zorder=3,
        )
    _log_axis(b, "y", [1, 1.5, 2, 3], lang)
    _log_axis(b, "x", list(true), lang)
    b.set_xticklabels([f"{lv}\n{S.decimal(lang)(round(v, 1))}" for lv, v in zip(T["lv"], true)])
    b.set_xlim(0.9, 3.3)
    b.set_ylim(0.85, 3.3)
    b.set_xlabel(T["xb"])
    b.set_ylabel(T["yb"])
    b.set_title(T["b1"], loc="left")
    from matplotlib.lines import Line2D

    h = [
        Line2D(
            [],
            [],
            color=S.color(m),
            ls=S.linestyle(m),
            marker=S.marker(m),
            ms=3.6,
            mec="white",
            mew=0.5,
            label=S.LABEL[lang][m],
        )
        for m in S.FIG_MODELS
        if m in bins or m in pred
    ]
    h.append(Line2D([], [], color=S.REF, lw=0.9, ls=(0, (4, 3)), label=T["diag"]))
    fig.legend(
        handles=h,
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 1.0),
        columnspacing=1.0,
        handlelength=2.6,
    )
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.39 / 1.8), w_pad=1.2)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_compression_{lang}.{ext}")
    plt.close(fig)


def fig_label_budget(lang: str) -> None:
    """Fig. 3: (a) test MAE against the number of labelled dishes, (b) 95th-percentile MAE relative to the full set."""
    budget = pd.read_csv(E.OUT / "label_budget.csv")
    budget = budget[budget["method"] == "loglin"]
    full = pd.read_csv(E.OUT / "calibration.csv").set_index("model")
    half = 0.5 * int(E.cfg()["calibration"]["n_dishes"])
    models = [
        m
        for m in E.cfg()["paper_models"]
        if m in full.index and full.loc[m, "n_calib"] >= half and m in set(budget["model"])
    ]
    plt = S.style()
    T = TXT[lang]
    fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 1.9))
    ticks = [10, 20, 50, 100, 200]
    m0 = "gemini-2.5-flash"
    g = budget[budget["model"] == m0].sort_values("n_calib")
    c = S.color(m0)
    a.fill_between(
        g["n_calib"], g["MAE_p05"], g["MAE_p95"], color=c, alpha=0.18, lw=0, label=T["band"]
    )
    a.plot(
        g["n_calib"],
        g["MAE_median"],
        color=c,
        marker=S.marker(m0),
        ms=3.2,
        mec="white",
        mew=0.5,
        label=T["med"],
    )
    unc, fl = float(g["MAE_uncal"].iloc[0]), float(full.loc[m0, "MAE_after_loglin"])
    a.axhline(unc, color=S.REF, lw=0.9, ls=":")
    a.axhline(fl, color=S.REF, lw=0.9, ls=(0, (4, 3)))
    a.text(205, unc - 1.5, T["uncal"], ha="right", va="top", fontsize=6.3, color=S.INK2)
    a.text(
        205,
        fl - 1.5,
        f"{T['full']} (n = {int(full.loc[m0, 'n_calib'])})",
        ha="right",
        va="top",
        fontsize=6.3,
        color=S.INK2,
    )
    _log_axis(a, "x", ticks, lang)
    a.set_xlim(9, 215)
    a.set_ylim(min(80, fl - 8), float(g["MAE_p95"].max()) + 5)
    a.set_xlabel(T["xn"])
    a.set_ylabel(T["yn"])
    a.set_title(T["a2"], loc="left")
    a.legend(loc="upper right", bbox_to_anchor=(1.0, 0.93))
    b.axhline(1.05, color=S.REF, lw=0.9, ls=(0, (4, 3)))
    b.text(10, 1.06, T["crit"], ha="left", va="bottom", fontsize=6.3, color=S.INK2)
    order = [m for m in S.FIG_MODELS + ["gemini-2.5-flash-lite"] if m in models]
    for m in order:
        gm = budget[budget["model"] == m].sort_values("n_calib")
        b.plot(
            gm["n_calib"],
            gm["MAE_p95"] / float(full.loc[m, "MAE_after_loglin"]),
            color=S.color(m),
            ls=S.linestyle(m),
            marker=S.marker(m),
            ms=3.0,
            mec="white",
            mew=0.5,
            label=S.LABEL[lang][m],
        )
    _log_axis(b, "x", ticks, lang)
    _log_axis(b, "y", [1, 1.05, 1.2, 1.5, 2, 3], lang)
    b.set_xlim(9, 215)
    b.set_ylim(0.98, None)
    b.set_xlabel(T["xn"])
    b.set_ylabel(T["yr"])
    b.set_title(T["b2"], loc="left")
    fig.legend(
        handles=b.get_legend_handles_labels()[0],
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 1.0),
        columnspacing=1.2,
        handlelength=2.6,
    )
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.366 / 1.9), w_pad=1.2)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_label_budget_{lang}.{ext}")
    plt.close(fig)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig_compression(n5k_bins(S.FIG_MODELS), fpb_levels(S.FIG_MODELS), "en")
    fig_label_budget("en")
    print("figures written to", FIG_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
