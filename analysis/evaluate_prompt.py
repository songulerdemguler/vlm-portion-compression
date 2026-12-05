"""Prompt variants: shared prompt, its English translation and the short English prompt, compared on
the same images.

Usage: python3 evaluate_prompt.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import evaluate as E
import evaluate_x as X
from common import RUNS_DIR, cfg, prompt_var_ids, read_jsonl

B = 2000
BASE = "shared"


def _variants() -> list[str]:
    """Prompt ids of the variants."""
    return list(cfg()["prompt_variants"]["prompts"])


def _paired_mae(a: pd.DataFrame, b: pd.DataFrame, col: str, gt: str, seed: int = 11) -> dict:
    """MAE with the shared prompt (a) and a variant (b) on the same dishes, and the bootstrap CI of the difference."""
    idx = a.index.intersection(b.index)
    ea = (a.loc[idx, col] - a.loc[idx, gt]).abs().values
    eb = (b.loc[idx, col] - b.loc[idx, gt]).abs().values
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(idx), (B, len(idx)))
    d = (eb - ea)[ix].mean(1)
    return {
        "n_paired": len(idx),
        "MAE_base": ea.mean(),
        "MAE_variant": eb.mean(),
        "dMAE": (eb - ea).mean(),
        "dMAE_lo": np.quantile(d, 0.025),
        "dMAE_hi": np.quantile(d, 0.975),
    }


def _geo(pred: pd.Series, gt: pd.Series) -> float:
    """Geometric mean bias in percent."""
    m = (pred > 0) & (gt > 0)
    return 100 * (np.exp(np.log(pred[m] / gt[m]).mean()) - 1)


def _beta(pred: pd.Series, gt: pd.Series) -> float:
    """Slope of ln predicted on ln true."""
    m = (pred > 0) & (gt > 0)
    return float(np.polyfit(np.log(gt[m]), np.log(pred[m]), 1)[0]) if m.sum() > 10 else np.nan


def energy_block(df: pd.DataFrame, ds: str, ids: list[str]) -> list[dict]:
    """Paired energy comparison of each variant with the shared prompt."""
    out = []
    d = df[(df["repeat"] == 0) & df["dish_id"].isin(ids)]
    for mid, g in d.groupby("model"):
        ok = g[g["ok"] & (g["kcal_final"] > 0) & (g["gt_kcal"] >= 10)]
        a = ok[ok["prompt"] == BASE].set_index("dish_id")
        for pid in _variants():
            allv = g[g["prompt"] == pid]
            b = ok[ok["prompt"] == pid].set_index("dish_id")
            if len(allv) < 20:
                continue
            idx = a.index.intersection(b.index)
            row = {
                "dataset": ds,
                "model": mid,
                "prompt": pid,
                "n_run": len(allv),
                "fail_pct": 100 * (~allv["ok"]).mean(),
            }
            row.update(_paired_mae(a, b, "kcal_final", "gt_kcal"))
            for tag, x in (("base", a.loc[idx]), ("variant", b.loc[idx])):
                row[f"biasE_{tag}_pct"] = _geo(x["kcal_final"], x["gt_kcal"])
                row[f"biasM_{tag}_pct"] = _geo(x["mass_g"], x["gt_mass_g"])
                row[f"betaM_{tag}"] = _beta(x["mass_g"], x["gt_mass_g"])
            s = np.log(b.loc[idx, "kcal_final"] / a.loc[idx, "kcal_final"]).values
            rng = np.random.default_rng(12)
            bs = s[rng.integers(0, len(s), (B, len(s)))].mean(1)
            row.update(
                {
                    "shiftE_pct": 100 * (np.exp(s.mean()) - 1),
                    "shiftE_lo": 100 * (np.exp(np.quantile(bs, 0.025)) - 1),
                    "shiftE_hi": 100 * (np.exp(np.quantile(bs, 0.975)) - 1),
                }
            )
            out.append(row)
    return out


def three_block(df: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
    """Level and slope on the dishes that are valid under all three prompts."""
    out = []
    d = df[
        (df["repeat"] == 0)
        & df["dish_id"].isin(ids)
        & df["ok"]
        & (df["kcal_final"] > 0)
        & (df["gt_kcal"] >= 10)
        & (df["mass_g"] > 0)
    ]
    P = [BASE, *_variants()]
    for mid, g in d.groupby("model"):
        if not all((g["prompt"] == p).any() for p in P):
            continue
        keep = set.intersection(*[set(g.loc[g["prompt"] == p, "dish_id"]) for p in P])
        for p in P:
            x = g[(g["prompt"] == p) & g["dish_id"].isin(keep)]
            out.append(
                {
                    "model": mid,
                    "prompt": p,
                    "n": len(x),
                    "MAE": (x["kcal_final"] - x["gt_kcal"]).abs().mean(),
                    "biasE_pct": _geo(x["kcal_final"], x["gt_kcal"]),
                    "biasM_pct": _geo(x["mass_g"], x["gt_mass_g"]),
                    "betaM": _beta(x["mass_g"], x["gt_mass_g"]),
                }
            )
    return pd.DataFrame(out)


def fpb_block(df: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
    """Within-food mass slope on FPB under each prompt."""
    out = []
    d = df[(df["repeat"] == 0) & df["dish_id"].isin(ids) & df["ok"] & (df["mass_g"] > 0)].copy()
    d["lx"], d["ly"] = np.log(d["gt_mass_g"].astype(float)), np.log(d["mass_g"])
    for mid, g in d.groupby("model"):
        if not set(_variants()) & set(g["prompt"]):
            continue
        keep = set.intersection(
            *[
                set(g.loc[g["prompt"] == p, "dish_id"])
                for p in [BASE, *_variants()]
                if (g["prompt"] == p).any()
            ]
        )
        for pid in [BASE, *_variants()]:
            p = g[(g["prompt"] == pid) & g["dish_id"].isin(keep)]
            if len(p) < 30:
                continue
            b, lo, hi, ng = X._within_slope(p, "ly", "lx", "group")
            lv = p.groupby(["group", "level"])[["ly", "lx"]].mean().unstack("level").dropna()
            py, ty = lv["ly"], lv["lx"]
            out.append(
                {
                    "model": mid,
                    "prompt": pid,
                    "n": len(p),
                    "n_foods": ng,
                    "beta_within": b,
                    "lo": lo,
                    "hi": hi,
                    "big_gt_small_pct": 100 * (py["big"] > py["small"]).mean(),
                    "true_ratio": float(np.exp((ty["big"] - ty["small"]).median())),
                    "pred_ratio": float(np.exp((py["big"] - py["small"]).median())),
                    "mass_bias_pct": 100 * (np.exp((p["ly"] - p["lx"]).mean()) - 1),
                }
            )
    return pd.DataFrame(out)


def load_x_all(ds: str) -> pd.DataFrame:
    """Runs of a dataset under all prompts."""
    import xdata

    files = [
        f
        for f in sorted(RUNS_DIR.glob(f"runs_{ds}_*.jsonl"))
        if f.name != f"runs_{ds}_calib.jsonl" and "smoke" not in f.name
    ]
    df = pd.DataFrame([r for f in files for r in read_jsonl(f)])
    df["model"] = df["key"].str.split("|").str[0]
    if "error" not in df:
        df["error"] = None
    infra = df["error"].fillna("").astype(str).str.contains(E.INFRA_ERR, regex=True)
    df = df[~infra].drop_duplicates("key", keep="first").copy()
    meta = xdata.by_id(ds)
    for k in ("gt_kcal", "gt_mass_g", "group", "level"):
        df[k] = df["dish_id"].map(lambda d, k=k: meta.get(d, {}).get(k))
    df["kcal_final"] = df["kcal_raw"]
    return df


def main() -> int:
    rows = []
    n5 = E.load()
    rows += energy_block(n5, "nutrition5k", prompt_var_ids("nutrition5k"))
    om = load_x_all("omni")
    rows += energy_block(om, "omni", prompt_var_ids("omni"))
    variants = pd.DataFrame(rows)
    variants.to_csv(E.OUT / "prompt_variants.csv", index=False)
    three = three_block(n5, prompt_var_ids("nutrition5k"))
    three.to_csv(E.OUT / "prompt_variants_three.csv", index=False)
    print(three.round(2).to_string(index=False))
    print()
    fpb_variants = fpb_block(load_x_all("fpb"), prompt_var_ids("fpb"))
    fpb_variants.to_csv(E.OUT / "prompt_variants_fpb.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(variants.round(2).to_string(index=False))
    print()
    print(fpb_variants.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
