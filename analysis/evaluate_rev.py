"""Additional analyses on Nutrition5k: failure-aware accuracy, calibration alternatives, food-group
shift, within-group mass slope, practical value of the intervals and the output-limit comparison.

Usage: python3 evaluate_rev.py
"""

from __future__ import annotations

import csv

import numpy as np
import pandas as pd

import evaluate as E
from common import DATA_DIR, available_test_dishes, calib_dishes, cfg

PM = lambda: [m for m in (cfg().get("paper_models") or [])]
MIN_GT = 10.0


def dominant_ingredient() -> dict[str, str]:
    """Ingredient with the largest mass in a Nutrition5k dish."""
    dom = {}
    for name in ("dish_metadata_cafe1.csv", "dish_metadata_cafe2.csv"):
        p = DATA_DIR / "metadata" / name
        if not p.exists():
            continue
        with open(p, newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                if not row or not row[0].startswith("dish_"):
                    continue
                ing, best = row[6:], None
                for j in range(0, len(ing) - 6, 7):
                    g = float(ing[j + 2])
                    if best is None or g > best[1]:
                        best = (ing[j + 1], g)
                nm = best[0] if best else "other"
                dom[row[0]] = "other" if nm == "deprecated" else nm
    return dom


def _test(df: pd.DataFrame, mid: str, min_gt: float = 0.0) -> pd.DataFrame:
    """Parsed test-split outputs of one model."""
    tv = E.main_view(df)
    return tv[
        (tv["model"] == mid)
        & tv["published"]
        & tv["kcal_final"].notna()
        & (tv["gt_kcal"] >= min_gt)
    ]


def _loglin(gt, pred):
    """Applies a log-linear calibration."""
    return E._loglin_fit(np.asarray(gt, float), np.asarray(pred, float))


def failure_aware_accuracy_table(df: pd.DataFrame) -> pd.DataFrame:
    """Failure-aware MAE. A dish without a parsed output receives the median energy of the labelled
    calibration set as a fallback estimate.
    """
    mv = E.main_view(df)
    c = E._calib_frame()
    fallback = float(np.median(c.drop_duplicates("dish_id")["gt"])) if not c.empty else np.nan
    pm = [m for m in PM() if m in set(mv["model"])]
    common = (
        set.intersection(*[set(mv[(mv["model"] == m) & mv["published"]]["dish_id"]) for m in pm])
        if pm
        else set()
    )
    out = []
    for mid, g in mv.groupby("model"):
        g = g[g["gt_kcal"].notna()]
        pub = g[g["published"]]
        prod = g[g["published_gated"]]
        fa = np.where(g["published"], g["kcal_final"], fallback)
        lo, hi = E._boot_ci(pub["err_final"].abs().values)
        cm = pub[pub["dish_id"].isin(common)]
        clo, chi = E._boot_ci(cm["err_final"].abs().values) if len(cm) > 2 else (np.nan, np.nan)
        m_ok = pub[(pub["mass_g"] > 0) & (pub["gt_mass_g"] > 0)]
        ape_m = (m_ok["mass_g"] - m_ok["gt_mass_g"]).abs() / m_ok["gt_mass_g"]
        out.append(
            {
                "model": mid,
                "attempted": len(g),
                "parse_ok_pct": 100 * g["ok"].mean(),
                "coverage_pct": 100 * g["published"].mean(),
                "prod_coverage_pct": 100 * g["published_gated"].mean(),
                "MAE": pub["err_final"].abs().mean(),
                "MAE_lo": lo,
                "MAE_hi": hi,
                "MAE_gated": prod["err_gated"].abs().mean(),
                "MAE_failure_aware": float(np.abs(fa - g["gt_kcal"].values).mean()),
                "fallback_kcal": fallback,
                "n_common": len(cm),
                "MAE_common": cm["err_final"].abs().mean(),
                "MAE_common_lo": clo,
                "MAE_common_hi": chi,
                "mass_MAPE_pct": 100 * ape_m.mean(),
                "mass_MdAPE_pct": 100 * ape_m.median(),
                "mass_within10_pct": 100 * (ape_m <= 0.10).mean(),
            }
        )
    t = pd.DataFrame(out).sort_values("MAE")
    t.to_csv(E.OUT / "accuracy_failure_aware.csv", index=False)
    return t


def calibration_methods_table(df: pd.DataFrame) -> pd.DataFrame:
    """Test MAE of alternative calibrators (scale, OLS, Theil-Sen, Huber, isotonic)."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import HuberRegressor, LinearRegression

    c = E._calib_frame()
    out = []
    for mid, g in c.groupby("model"):
        t = _test(df, mid)
        if len(g) < 100 or t.empty:
            continue
        gy, gx = g["gt"].values, g["kcal_final"].values
        x, y = t["kcal_final"].values, t["gt_kcal"].values
        lx, lgx = np.log(np.maximum(x, 1)), np.log(gx)
        preds = {"none": x, "scale_wmedian": E._wmedian_k(gy, gx) * x}
        ols = LinearRegression().fit(lgx[:, None], np.log(gy))
        preds["loglin_ols"] = np.exp(ols.predict(lx[:, None]))
        hub = HuberRegressor().fit(lgx[:, None], np.log(gy))
        preds["loglin_huber"] = np.exp(hub.predict(lx[:, None]))
        a, b = _loglin(gy, gx)
        preds["loglin_theilsen"] = np.exp(a) * np.maximum(x, 1) ** b
        lin = LinearRegression().fit(gx[:, None], gy)
        preds["kcal_linear_ols"] = np.maximum(lin.predict(x[:, None]), 0)
        iso = IsotonicRegression(out_of_bounds="clip").fit(lgx, np.log(gy))
        preds["isotonic_log"] = np.exp(iso.predict(lx))
        base = np.abs(x - y)
        for meth, p in preds.items():
            ae = np.abs(p - y)
            lo, hi = E._boot_ci(ae - base)
            out.append(
                {
                    "model": mid,
                    "method": meth,
                    "n_calib": len(g),
                    "n_test": len(t),
                    "MAE": ae.mean(),
                    "MAE_pct_of_mean": 100 * ae.mean() / y.mean(),
                    "delta_vs_none": (ae - base).mean(),
                    "delta_lo": lo,
                    "delta_hi": hi,
                    "bias_geo_pct": 100
                    * (np.exp(np.mean(np.log(np.maximum(p, 1) / np.maximum(y, 1)))) - 1),
                }
            )
    r = pd.DataFrame(out)
    r.to_csv(E.OUT / "calibration_methods.csv", index=False)
    return r


def food_group_shift_table(
    df: pd.DataFrame, folds: int = 5, reps: int = 20, seed: int = 31
) -> pd.DataFrame:
    """Calibration under food-group shift. The calibration set excludes the dominant-ingredient groups
    of the test fold and is compared with random calibration subsets of the same size.
    """
    dom = dominant_ingredient()
    c = E._calib_frame()
    rng = np.random.default_rng(seed)
    groups = sorted({dom.get(d, "other") for d in available_test_dishes() + calib_dishes()})
    perm = rng.permutation(len(groups))
    fold_of = {groups[i]: int(k % folds) for k, i in enumerate(perm)}
    out = []
    for mid, g in c.groupby("model"):
        t = _test(df, mid)
        if len(g) < 100 or t.empty:
            continue
        g = g.assign(fold=g["dish_id"].map(lambda d: fold_of[dom.get(d, "other")]))
        t = t.assign(fold=t["dish_id"].map(lambda d: fold_of[dom.get(d, "other")]))
        ae_lgo, ae_rand, ae_all, ae_raw, n_cal = [], [], [], [], []
        a_all, b_all = _loglin(g["gt"], g["kcal_final"])
        for f in range(folds):
            tf = t[t["fold"] == f]
            gf = g[g["fold"] != f]
            if tf.empty or len(gf) < 30:
                continue
            x, y = tf["kcal_final"].values, tf["gt_kcal"].values
            a, b = _loglin(gf["gt"], gf["kcal_final"])
            ae_lgo += list(np.abs(np.exp(a) * x**b - y))
            ae_all += list(np.abs(np.exp(a_all) * x**b_all - y))
            ae_raw += list(np.abs(x - y))
            rr = []
            for _ in range(reps):
                s = g.sample(len(gf), replace=False, random_state=int(rng.integers(1e9)))
                ar, br = _loglin(s["gt"], s["kcal_final"])
                rr.append(np.abs(np.exp(ar) * x**br - y))
            ae_rand += list(np.mean(rr, axis=0))
            n_cal.append(len(gf))
        d = np.array(ae_lgo) - np.array(ae_rand)
        lo, hi = E._boot_ci(d)
        out.append(
            {
                "model": mid,
                "n_test": len(ae_lgo),
                "n_groups": len(groups),
                "mean_n_calib": float(np.mean(n_cal)),
                "MAE_raw": np.mean(ae_raw),
                "MAE_all_calib": np.mean(ae_all),
                "MAE_random_matched": np.mean(ae_rand),
                "MAE_leave_group_out": np.mean(ae_lgo),
                "shift_cost": d.mean(),
                "shift_cost_lo": lo,
                "shift_cost_hi": hi,
            }
        )
    r = pd.DataFrame(out)
    r.to_csv(E.OUT / "food_group_shift.csv", index=False)
    return r


def _within_slope(x: np.ndarray, y: np.ndarray, grp: np.ndarray) -> float:
    """Slope of y on x after removing group means."""
    xd = x - pd.Series(x).groupby(grp).transform("mean").values
    yd = y - pd.Series(y).groupby(grp).transform("mean").values
    return float(np.sum(xd * yd) / np.sum(xd**2))


def mass_slope_fixed_effects_table(
    df: pd.DataFrame, min_group: int = 3, B: int = 1000, seed: int = 37
) -> pd.DataFrame:
    """Mass slope with dominant-ingredient fixed effects, which removes confounding by food type. CIs
    come from a bootstrap over groups.
    """
    dom = dominant_ingredient()
    rng = np.random.default_rng(seed)
    out = []
    for mid, g in E.main_view(df).groupby("model"):
        t = E._log_ratios(g[g["published"]])
        t = t.assign(grp=t["dish_id"].map(lambda d: dom.get(d, "other")))
        vc = t["grp"].value_counts()
        t = t[t["grp"].isin(vc[vc >= min_group].index)]
        if len(t) < 60:
            continue
        res = {"model": mid, "n": len(t), "n_groups": t["grp"].nunique()}
        for tag, xc, yc in (("M", "gt_mass_g", "mass_g"), ("E", "gt_kcal", "kcal_final")):
            x, y, gr = np.log(t[xc].values), np.log(t[yc].values), t["grp"].values
            bw = _within_slope(x, y, gr)
            bp = float(np.polyfit(x, y, 1)[0])
            ug = np.unique(gr)
            idx = {k: np.where(gr == k)[0] for k in ug}
            bs = []
            for _ in range(B):
                pick = rng.choice(ug, len(ug))
                ix = np.concatenate([idx[k] for k in pick])
                lab = np.concatenate([np.full(len(idx[k]), j) for j, k in enumerate(pick)])
                bs.append(_within_slope(x[ix], y[ix], lab))
            res.update(
                {
                    f"beta_{tag}_within": bw,
                    f"beta_{tag}_within_lo": float(np.quantile(bs, 0.025)),
                    f"beta_{tag}_within_hi": float(np.quantile(bs, 0.975)),
                    f"beta_{tag}_pooled": bp,
                }
            )
        out.append(res)
    r = pd.DataFrame(out)
    r.to_csv(E.OUT / "mass_slope_fixed_effects.csv", index=False)
    return r


BANDS = (300.0, 600.0)


def _band(v):
    """Energy band of a value (below 300, 300 to 600, above 600 kcal)."""
    return np.digitize(v, BANDS)


def practical_value_table(df: pd.DataFrame, alpha: float = 0.1) -> pd.DataFrame:
    """Hit rates within 20%, 30% and 50%, band classification accuracy and width of the intervals."""
    c = E._calib_frame()
    fit_ids, conf_ids = E.conformal_split()
    prior = c.drop_duplicates("dish_id")["gt"].values
    p5, p95 = np.quantile(prior, [0.05, 0.95])
    out = []
    for mid, g in c.groupby("model"):
        t = _test(df, mid, MIN_GT)
        t = t[t["kcal_final"] > 0]
        gf, gc = g[g["dish_id"].isin(fit_ids)], g[g["dish_id"].isin(conf_ids)]
        if len(gf) < 30 or len(gc) < 30 or t.empty:
            continue
        x, y = t["kcal_final"].values, t["gt_kcal"].values
        cal = E._calibrators(gf["gt"].values, gf["kcal_final"].values)
        for meth in ("none", "scale", "loglin"):
            f = cal[meth]
            p = np.exp(f(x))
            gcm = g if meth == "none" else gc
            q = E._qconf(np.abs(np.log(gcm["gt"].values) - f(gcm["kcal_final"].values)), alpha)
            lo, hi = p * np.exp(-q), p * np.exp(q)
            decisive = _band(lo) == _band(hi)
            rel = np.abs(p - y) / y
            out.append(
                {
                    "model": mid,
                    "method": meth,
                    "n_test": len(t),
                    "within20_pct": 100 * (rel <= 0.2).mean(),
                    "within30_pct": 100 * (rel <= 0.3).mean(),
                    "within50_pct": 100 * (rel <= 0.5).mean(),
                    "band_acc_pct": 100 * (_band(p) == _band(y)).mean(),
                    "band_acc_majority_pct": 100 * max(np.mean(_band(y) == k) for k in range(3)),
                    "decisive_pct": 100 * decisive.mean(),
                    "decisive_band_acc_pct": 100 * (_band(p[decisive]) == _band(y[decisive])).mean()
                    if decisive.any()
                    else np.nan,
                    "interval_factor": float(np.exp(q)),
                    "prior_p5": p5,
                    "prior_p95": p95,
                    "info_gain_logwidth": 1 - 2 * q / np.log(p95 / p5),
                }
            )
    r = pd.DataFrame(out)
    r.to_csv(E.OUT / "practical_value.csv", index=False)
    return r


def output_limit_table(
    df: pd.DataFrame,
    lo: str = "gemini-3.5-flash-lite",
    hi: str = "gemini-3.5-flash-lite@8k",
    B: int = 2000,
    seed: int = 1,
) -> pd.DataFrame:
    """Paired MAE of Gemini 3.5 Flash-Lite at the two output limits, on dishes parsed at both."""
    test = set(E.main_view(df)["dish_id"])
    d = df[
        (df["repeat"] == 0)
        & (df["prompt"] == "shared")
        & df["ok"]
        & (df["kcal_raw"] > 0)
        & df["dish_id"].isin(test)
    ]
    a, b = d[d["model"] == lo].set_index("dish_id"), d[d["model"] == hi].set_index("dish_id")
    ix = a.index.intersection(b.index)
    ea = (a.loc[ix, "kcal_raw"] - a.loc[ix, "gt_kcal"]).abs().values
    eb = (b.loc[ix, "kcal_raw"] - b.loc[ix, "gt_kcal"]).abs().values
    rng = np.random.default_rng(seed)
    bs = (eb - ea)[rng.integers(0, len(ix), (B, len(ix)))].mean(1)
    r = pd.DataFrame(
        [
            {
                "model_low": lo,
                "model_high": hi,
                "n_low": len(a),
                "n_high": len(b),
                "n_common": len(ix),
                "MAE_low_common": ea.mean(),
                "MAE_high_common": eb.mean(),
                "dMAE": (eb - ea).mean(),
                "dMAE_lo": np.quantile(bs, 0.025),
                "dMAE_hi": np.quantile(bs, 0.975),
            }
        ]
    )
    r.to_csv(E.OUT / "output_limit.csv", index=False)
    return r


def main() -> int:
    df = E.load()
    analyses = (
        failure_aware_accuracy_table,
        calibration_methods_table,
        food_group_shift_table,
        mass_slope_fixed_effects_table,
        practical_value_table,
        output_limit_table,
    )
    for analysis in analyses:
        table = analysis(df)
        print(f"\n{analysis.__name__}\n{table.round(3).to_string(index=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
