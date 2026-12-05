"""Analyses on FPB and OmniFood8K: accuracy, between-image and within-food mass slope, and transfer of
the Nutrition5k calibration and conformal quantile.

Usage: python3 evaluate_x.py --dataset fpb|omni
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats

import evaluate as E
import xdata
from common import RUNS_DIR, read_jsonl

ALPHA = 0.1


def load_x(ds: str, calib: bool = False) -> pd.DataFrame:
    """Shared-prompt runs of a dataset joined with its ground truth. calib selects the calibration runs."""
    files = sorted(RUNS_DIR.glob(f"runs_{ds}_*.jsonl"))
    files = [
        f for f in files if (f.name == f"runs_{ds}_calib.jsonl") == calib and "smoke" not in f.name
    ]
    rows = [r for f in files for r in read_jsonl(f)]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df = df[df["prompt"] == "shared"].copy()
    df["model"] = df["key"].str.split("|").str[0]
    if "error" not in df:
        df["error"] = None
    infra = df["error"].fillna("").astype(str).str.contains(E.INFRA_ERR, regex=True)
    df = df[~infra].drop_duplicates("key", keep="first").copy()
    meta = xdata.by_id(ds)
    for k in ("gt_kcal", "gt_mass_g", "group", "level"):
        df[k] = df["dish_id"].map(lambda d, k=k: meta.get(d, {}).get(k))
    for c in (
        "kcal_final",
        "kcal_raw",
        "mass_g",
        "atwater_decision",
        "atwater_total_dev",
        "confidence",
    ):
        if c not in df:
            df[c] = np.nan
    df["published_gated"] = df["ok"] & (df["atwater_decision"] != "reject")
    if E.VIEW == "raw":
        df["kcal_final"] = df["kcal_raw"]
        df["published"] = df["ok"] & (df["kcal_raw"].notna() | df["mass_g"].notna())
    else:
        df["published"] = df["published_gated"]
    return df


def _slope(x, y):
    """Least-squares slope of y on x."""
    return float(np.polyfit(x, y, 1)[0])


def _within_slope(df: pd.DataFrame, y: str, x: str, g: str) -> tuple[float, float, float, int]:
    """Slope with group fixed effects and a bootstrap CI over groups."""
    d = df[[y, x, g]].dropna()
    d = d[d.groupby(g)[x].transform("nunique") >= 2]
    if d[g].nunique() < 5:
        return np.nan, np.nan, np.nan, 0
    dm = d.copy()
    dm[x] = d[x] - d.groupby(g)[x].transform("mean")
    dm[y] = d[y] - d.groupby(g)[y].transform("mean")
    b = _slope(dm[x], dm[y])
    groups = dm[g].unique()
    rng = np.random.default_rng(9)
    bs = []
    for _ in range(1000):
        gs = rng.choice(groups, len(groups))
        s = pd.concat([dm[dm[g] == gg] for gg in gs])
        bs.append(_slope(s[x], s[y]))
    return b, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)), int(d[g].nunique())


def accuracy_and_slope_tables(
    df: pd.DataFrame, has_energy: bool
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Accuracy and error decomposition per model, and the between-image and within-food mass slopes."""
    acc, slope = [], []
    for mid, g in df[df["repeat"] == 0].groupby("model"):
        p = g[g["published"] & (g["mass_g"] > 0)].copy()
        row = {
            "model": mid,
            "attempted": len(g),
            "fail_pct": 100 * (~g["ok"]).mean(),
            "reject_pct": 100 * (g["atwater_decision"] == "reject").mean(),
            "n": len(p),
        }
        p["r_M"] = np.log(p["mass_g"] / p["gt_mass_g"])
        row.update(
            {
                "mass_MAE_g": (p["mass_g"] - p["gt_mass_g"]).abs().mean(),
                "mass_bias_pct": 100 * (np.exp(p["r_M"].mean()) - 1),
            }
        )
        if has_energy:
            e = p[(p["kcal_final"] > 0) & (p["gt_kcal"] >= 10)].copy()
            e["r_E"] = np.log(e["kcal_final"] / e["gt_kcal"])
            e["r_M"] = np.log(e["mass_g"] / e["gt_mass_g"])
            e["r_D"] = e["r_E"] - e["r_M"]
            vE = e["r_E"].var()
            row.update(
                {
                    "MAE_kcal": (e["kcal_final"] - e["gt_kcal"]).abs().mean(),
                    "MAE_pct_of_mean": 100
                    * (e["kcal_final"] - e["gt_kcal"]).abs().mean()
                    / e["gt_kcal"].mean(),
                    "bias_kcal": (e["kcal_final"] - e["gt_kcal"]).mean(),
                    "bias_E_pct": 100 * (np.exp(e["r_E"].mean()) - 1),
                    "bias_D_pct": 100 * (np.exp(e["r_D"].mean()) - 1),
                    "share_M": e["r_M"].var() / vE,
                    "share_D": e["r_D"].var() / vE,
                    "corr_rM_rD": e[["r_M", "r_D"]].corr().iloc[0, 1],
                    "atw~|rM|": stats.spearmanr(e["atwater_total_dev"], e["r_M"].abs())[0],
                }
            )
        acc.append(row)
        p["lx"], p["ly"] = np.log(p["gt_mass_g"]), np.log(p["mass_g"])
        b_btw = _slope(p["lx"], p["ly"]) if len(p) > 10 else np.nan
        b_w, lo, hi, ng = _within_slope(p, "ly", "lx", "group")
        srow = {
            "model": mid,
            "n": len(p),
            "beta_M_between": b_btw,
            "beta_M_within": b_w,
            "beta_M_within_lo": lo,
            "beta_M_within_hi": hi,
            "n_groups": ng,
        }
        if p["level"].notna().any():
            for lv in ("small", "average", "big"):
                q = p[p["level"] == lv]
                srow[f"massbias_{lv}_pct"] = (
                    100 * (np.exp(q["r_M"].mean()) - 1) if len(q) else np.nan
                )
            lv_ = p.groupby(["group", "level"])[["ly", "lx"]].mean().unstack("level")
            lv_ = lv_.dropna()
            if len(lv_) >= 5:
                py, ty = lv_["ly"], lv_["lx"]
                order = (py["small"] < py["average"]) & (py["average"] < py["big"])
                pair = py["big"] > py["small"]
                contrast = (py["big"] - py["small"]) / (ty["big"] - ty["small"])
                srow.update(
                    {
                        "n_classes": len(lv_),
                        "order_ok_pct": 100 * order.mean(),
                        "big_gt_small_pct": 100 * pair.mean(),
                        "contrast_median": float(contrast.median()),
                        "true_big_small_ratio": float(np.exp((ty["big"] - ty["small"]).median())),
                        "pred_big_small_ratio": float(np.exp((py["big"] - py["small"]).median())),
                    }
                )
        slope.append(srow)
    return pd.DataFrame(acc), pd.DataFrame(slope)


def _fit_loglin(y_true, y_pred):
    """Log-linear calibration fitted with the Theil-Sen estimator."""
    b, a = stats.theilslopes(np.log(y_true), np.log(y_pred))[:2]
    return float(a), float(b)


LOCAL_SPLIT_SEED = 20261130


def _q(scores, alpha=ALPHA):
    """Conformal quantile of the scores."""
    n = len(scores)
    lvl = np.ceil((n + 1) * (1 - alpha)) / n
    return np.inf if lvl > 1 else float(np.quantile(scores, lvl, method="higher"))


def n5k_calibration(model: str, target: str):
    """Log-linear calibration and conformal quantile learned on the Nutrition5k calibration set."""
    c = E._calib_frame()
    if c.empty:
        return None
    g = c[c["model"] == model]
    if target == "mass":
        gt = xdata_n5k_mass()
        g = g[g["mass_g"] > 0].copy()
        g["t"] = g["dish_id"].map(gt)
        g = g[g["t"] > 0]
        pred = g["mass_g"].values
    else:
        g = g[g["kcal_final"] > 0].copy()
        g["t"] = g["gt"]
        pred = g["kcal_final"].values
    if len(g) < 30:
        return None
    fit_ids, conf_ids = E.conformal_split()
    f, c = g["dish_id"].isin(fit_ids).values, g["dish_id"].isin(conf_ids).values
    a, b = _fit_loglin(g["t"].values[f], pred[f])
    sc = np.abs(np.log(g["t"].values[c]) - (a + b * np.log(pred[c])))
    return a, b, _q(sc)


def xdata_n5k_mass():
    """True mass of the Nutrition5k dishes."""
    from common import read_ground_truth

    return {d: v["mass_g"] for d, v in read_ground_truth().items()}


def transfer_table(df: pd.DataFrame, dfc: pd.DataFrame, ds: str, has_energy: bool) -> pd.DataFrame:
    """Transfer of the Nutrition5k calibration and conformal quantile to the dataset, compared with a
    calibration learned on local labels.
    """
    out = []
    target = "kcal" if has_energy else "mass"
    ycol, tcol = ("kcal_final", "gt_kcal") if has_energy else ("mass_g", "gt_mass_g")
    for mid, g in df[(df["repeat"] == 0)].groupby("model"):
        t = g[g["published"] & (g[ycol] > 0) & (g[tcol] > (10 if has_energy else 1))]
        if len(t) < 30:
            continue
        y, pred = t[tcol].values, t[ycol].values
        row = {"model": mid, "target": target, "n_test": len(t), "MAE_raw": np.abs(pred - y).mean()}
        n5 = n5k_calibration(mid, target)
        if n5:
            a, b, q = n5
            cal = np.exp(a) * pred**b
            row.update(
                {
                    "n5k_b": b,
                    "MAE_n5k_cal": np.abs(cal - y).mean(),
                    "cov_n5k_q": np.mean((y >= cal * np.exp(-q)) & (y <= cal * np.exp(q))),
                    "n5k_factor": np.exp(q),
                }
            )
        if ds == "omni" and not dfc.empty:
            c = dfc[(dfc["model"] == mid) & dfc["published"] & (dfc[ycol] > 0) & (dfc[tcol] > 10)]
            if len(c) >= 30:
                ids = np.array(sorted(dfc["dish_id"].unique()))
                fit_ids = set(
                    ids[
                        np.random.default_rng(LOCAL_SPLIT_SEED).permutation(len(ids))[
                            : len(ids) // 2
                        ]
                    ]
                )
                cf, cc = c[c["dish_id"].isin(fit_ids)], c[~c["dish_id"].isin(fit_ids)]
                a, b = _fit_loglin(cf[tcol].values, cf[ycol].values)
                sc = np.abs(np.log(cc[tcol].values) - (a + b * np.log(cc[ycol].values)))
                q = _q(sc)
                cal = np.exp(a) * pred**b
                row.update(
                    {
                        "local_n": len(c),
                        "local_b": b,
                        "MAE_local_cal": np.abs(cal - y).mean(),
                        "cov_local_q": np.mean((y >= cal * np.exp(-q)) & (y <= cal * np.exp(q))),
                        "local_factor": np.exp(q),
                    }
                )
        elif ds == "fpb":
            rng = np.random.default_rng(3)
            groups = t["group"].unique()
            maes, covs, facs = [], [], []
            for _ in range(50):
                cg = set(rng.choice(groups, len(groups) // 2, replace=False))
                c, te = t[t["group"].isin(cg)], t[~t["group"].isin(cg)]
                fg = set(rng.choice(sorted(cg), len(cg) // 2, replace=False))
                cf, cc = c[c["group"].isin(fg)], c[~c["group"].isin(fg)]
                a, b = _fit_loglin(cf[tcol].values, cf[ycol].values)
                sc = np.abs(np.log(cc[tcol].values) - (a + b * np.log(cc[ycol].values)))
                q = _q(sc)
                cal = np.exp(a) * te[ycol].values ** b
                yy = te[tcol].values
                maes.append(np.abs(cal - yy).mean())
                facs.append(np.exp(q))
                covs.append(np.mean((yy >= cal * np.exp(-q)) & (yy <= cal * np.exp(q))))
            row.update(
                {
                    "local_n": "half of each class",
                    "MAE_local_cal": np.mean(maes),
                    "cov_local_q": np.mean(covs),
                    "cov_local_p05": np.quantile(covs, 0.05),
                    "local_factor": np.mean(facs),
                }
            )
        out.append(row)
    return pd.DataFrame(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["fpb", "omni"], required=True)
    ds = ap.parse_args().dataset
    has_energy = ds == "omni"
    out_dir = E.OUT / ds
    out_dir.mkdir(parents=True, exist_ok=True)
    df, dfc = load_x(ds), load_x(ds, calib=True)
    if df.empty:
        raise SystemExit(f"no model outputs found (runs_{ds}_*.jsonl)")
    acc, slope = accuracy_and_slope_tables(df, has_energy)
    trans = transfer_table(df, dfc, ds, has_energy)
    for name, t in (
        ("accuracy_decomposition", acc),
        ("mass_slope", slope),
        ("calibration_transfer", trans),
    ):
        t.to_csv(out_dir / f"{name}.csv", index=False)
        print(f"\n{name}\n{t.round(3).to_string(index=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
