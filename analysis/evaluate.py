"""Main analyses on Nutrition5k.

Reads outputs/runs_*.jsonl and writes one CSV per analysis to tables/. The default view uses the
energy reported by the model (kcal_raw). EVAL_VIEW=gated repeats the analyses after the Atwater
consistency gate, where rejected outputs count as not published, and writes to tables/view_gated/.

Usage: python3 evaluate.py
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy import stats

from common import RUNS_DIR, TABLES_DIR, calib_dishes, cfg, read_ground_truth, read_jsonl

VIEW = os.environ.get("EVAL_VIEW", "raw")
assert VIEW in ("raw", "gated"), VIEW
OUT = TABLES_DIR if VIEW == "raw" else TABLES_DIR / f"view_{VIEW}"
OUT.mkdir(parents=True, exist_ok=True)

CONF_RANK = {"high": 0, "medium": 1, "low": 2}
FAMILY = {
    "openai": "OpenAI (cloud)",
    "gemini": "Google (cloud)",
    "anthropic": "Claude (cloud)",
    "local": "Local (Ollama)",
}
INFRA_ERR = r"LLMRateLimited|no credits|insufficient_quota|\b401\b|\b403\b|APIConnection|timed out|LLMUnavailable"


# --- Loading and shared helpers ---


def load() -> pd.DataFrame:
    """Nutrition5k test-split runs joined with the ground truth.

    Calls that failed for infrastructure reasons (quota, authorisation, timeout) are dropped. When a
    call was retried, the first attempt that reached the model is kept.
    """
    files = [
        f
        for f in sorted(RUNS_DIR.glob("runs_*.jsonl"))
        if f.name != "runs_calib.jsonl" and not f.name.startswith(("runs_fpb_", "runs_omni_"))
    ]
    rows = [r for f in files for r in read_jsonl(f)]
    if not rows:
        raise SystemExit("no model outputs found in outputs/")
    df = pd.DataFrame(rows)
    df["model"] = df["key"].str.split("|").str[0]
    infra = df["error"].fillna("").str.contains(INFRA_ERR, regex=True)
    df = df[~infra].drop_duplicates("key", keep="first").copy()
    for c in (
        "kcal_final",
        "kcal_raw",
        "atwater_decision",
        "confidence",
        "atwater_total_dev",
        "mass_g",
        "protein_g",
        "carb_g",
        "fat_g",
    ):
        if c not in df:
            df[c] = np.nan
    gt = read_ground_truth()
    for k in ("kcal", "mass_g", "fat_g", "carb_g", "protein_g", "n_ingr"):
        df[f"gt_{k}"] = df["dish_id"].map(lambda d, k=k: gt.get(d, {}).get(k, np.nan))
    prov = {m.get("label", m["id"]): (m.get("provider") or "local") for m in cfg()["models"]}
    df["family"] = df["model"].map(lambda m: FAMILY[prov.get(m, "local")])
    df["published"] = df["ok"] & (df.get("atwater_decision") != "reject")
    df["err_final"] = df["kcal_final"] - df["gt_kcal"]
    df["err_raw"] = df["kcal_raw"] - df["gt_kcal"]
    df["kcal_gated"], df["published_gated"], df["err_gated"] = (
        df["kcal_final"],
        df["published"],
        df["err_final"],
    )
    if VIEW == "raw":
        df["kcal_final"] = df["kcal_raw"]
        df["published"] = df["ok"] & df["kcal_raw"].notna()
        df["err_final"] = df["err_raw"]
    return df


def main_view(df: pd.DataFrame) -> pd.DataFrame:
    """First run of every model with the shared prompt."""
    return df[(df["prompt"] == "shared") & (df["repeat"] == 0)]


def _boot_ci(x: np.ndarray, fn=np.mean, B: int | None = None, seed: int = 7):
    """Bootstrap confidence interval of a statistic."""
    B = B or int(cfg()["evaluation"]["bootstrap"])
    a = (1 - float(cfg()["evaluation"]["ci"])) / 2
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    bs = [fn(rng.choice(x, len(x))) for _ in range(B)]
    return tuple(np.quantile(bs, [a, 1 - a]))


def _log_ratios(t: pd.DataFrame, kcal_col: str = "kcal_final") -> pd.DataFrame:
    """Log error ratios r_E = r_M + r_D, where r_M is the log mass ratio (portion) and r_D the log
    energy-density ratio. Outputs with an implausible energy density are dropped.
    """
    t = t[
        (t[kcal_col] > 0) & (t["mass_g"] > 0) & (t["gt_kcal"] >= 10) & (t["gt_mass_g"] > 0)
    ].copy()
    dens = t[kcal_col] / t["mass_g"]
    t = t[(dens >= RHO_MIN) & (dens <= RHO_MAX)]
    t["r_E"] = np.log(t[kcal_col] / t["gt_kcal"])
    t["r_M"] = np.log(t["mass_g"] / t["gt_mass_g"])
    t["r_D"] = t["r_E"] - t["r_M"]
    return t


_CALIB_CACHE: dict = {}


def _calib_frame() -> pd.DataFrame:
    """Runs on the labelled calibration set (training split) with their ground truth."""
    if "c" in _CALIB_CACHE:
        return _CALIB_CACHE["c"].copy()
    cal = read_jsonl(RUNS_DIR / "runs_calib.jsonl")
    if not cal:
        return pd.DataFrame()
    gt = read_ground_truth()
    c = pd.DataFrame(cal)
    c["model"] = c["key"].str.split("|").str[0]
    if VIEW == "raw":
        c["kcal_final"] = c["kcal_raw"]
        c = c[c["ok"] & (c["kcal_final"] > 0)]
    else:
        c = c[c["ok"] & (c["atwater_decision"] != "reject") & (c["kcal_final"] > 0)]
    c = c.drop_duplicates("key", keep="first").copy()
    c["gt"] = c["dish_id"].map(lambda d: gt[d]["kcal"])
    c["gt_mass_g"] = c["dish_id"].map(lambda d: gt[d]["mass_g"])
    c = c[c["gt"] >= 10]
    _CALIB_CACHE["c"] = c
    return c.copy()


def _wmedian_k(gt: np.ndarray, pred: np.ndarray) -> float:
    """Scale factor k that minimises sum |gt - k * pred|, the weighted median of gt / pred."""
    ratio = gt / pred
    o = np.argsort(ratio)
    cw = np.cumsum(pred[o])
    return float(ratio[o][np.searchsorted(cw, cw[-1] / 2)])


def _loglin_fit(gt: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    """Log-linear calibration ln E = a + b ln E_hat, fitted with the Theil-Sen estimator."""
    b, a = stats.theilslopes(np.log(gt), np.log(pred))[:2]
    return float(a), float(b)


# --- Accuracy ---


def _acc(err: pd.Series, gt: pd.Series, pred: pd.Series) -> dict:
    """MAE with bootstrap CI, MAE relative to the mean, median APE, bias and Pearson correlation."""
    ae = err.abs()
    mn = float(cfg()["dataset"]["min_gt_kcal_for_mape"])
    m = gt >= mn
    lo, hi = _boot_ci(ae.values)
    r = stats.pearsonr(pred, gt)[0] if len(ae) > 2 else np.nan
    return {
        "n": len(ae),
        "MAE": ae.mean(),
        "MAE_lo": lo,
        "MAE_hi": hi,
        "MAE_pct_of_mean": 100 * ae.mean() / gt.mean() if gt.mean() > 0 else np.nan,
        "MedAPE": 100 * (ae[m] / gt[m]).median(),
        "bias": err.mean(),
        "pearson_r": r,
    }


def accuracy_table(df: pd.DataFrame) -> pd.DataFrame:
    """Energy accuracy per model, with parse-failure and rejection rates."""
    out = []
    for mid, g in main_view(df).groupby("model"):
        p = g[g["published"]]
        row = {
            "model": mid,
            "family": g["family"].iloc[0],
            "attempted": len(g),
            "fail_pct": 100 * (~g["ok"]).mean(),
            "reject_pct": 100 * (g["atwater_decision"] == "reject").mean(),
            "coverage_pct": 100 * g["published"].mean(),
        }
        row.update(_acc(p["err_final"], p["gt_kcal"], p["kcal_final"]))
        out.append(row)
    t = pd.DataFrame(out).sort_values("MAE")
    t.to_csv(OUT / "accuracy.csv", index=False)
    return t


def macronutrient_table(df: pd.DataFrame) -> pd.DataFrame:
    """MAE of mass and macronutrients."""
    out = []
    for mid, g in main_view(df).groupby("model"):
        p = g[g["published"]]
        row = {"model": mid}
        for pred, gt in (
            ("mass_g", "gt_mass_g"),
            ("protein_g", "gt_protein_g"),
            ("carb_g", "gt_carb_g"),
            ("fat_g", "gt_fat_g"),
        ):
            ae = (p[pred] - p[gt]).abs()
            row[f"{pred}_MAE"] = ae.mean()
            row[f"{pred}_MAE_pct"] = 100 * ae.mean() / p[gt].mean()
        out.append(row)
    t = pd.DataFrame(out)
    t.to_csv(OUT / "macronutrients.csv", index=False)
    return t


def atwater_gate_table(df: pd.DataFrame) -> pd.DataFrame:
    """Effect of the Atwater gate: share accepted, rebalanced and rejected, and the MAE before and after."""
    out = []
    for mid, g in main_view(df).groupby("model"):
        ok = g[g["ok"]]
        reb = ok[ok["atwater_decision"] == "rebalance"]
        rej = ok[ok["atwater_decision"] == "reject"]
        acc = ok[ok["atwater_decision"] == "accept"]
        out.append(
            {
                "model": mid,
                "n_ok": len(ok),
                "accept_pct": 100 * len(acc) / max(len(ok), 1),
                "rebalance_pct": 100 * len(reb) / max(len(ok), 1),
                "reject_pct": 100 * len(rej) / max(len(ok), 1),
                "MAE_raw_all": ok["err_raw"].abs().mean(),
                "MAE_gated": g.loc[g["published_gated"], "err_gated"].abs().mean(),
                "MAE_rebalanced_before": reb["err_raw"].abs().mean(),
                "MAE_rebalanced_after": reb["err_gated"].abs().mean(),
                "MAE_accepted": acc["err_raw"].abs().mean(),
                "MAE_rejected_raw": rej["err_raw"].abs().mean(),
                "atwater_dev_vs_abs_err_spearman": stats.spearmanr(
                    ok["atwater_total_dev"], ok["err_raw"].abs()
                )[0]
                if len(ok) > 3
                else np.nan,
            }
        )
    t = pd.DataFrame(out)
    t.to_csv(OUT / "atwater_gate.csv", index=False)
    return t


# --- Error decomposition and portion slope ---


def error_decomposition_table(df: pd.DataFrame) -> pd.DataFrame:
    """Variance decomposition Var(r_E) = Var(r_M) + Var(r_D) + 2 Cov(r_M, r_D) per model."""
    out = []
    mv = main_view(df)
    n_low = int(mv.drop_duplicates("dish_id")["gt_kcal"].lt(10).sum())
    for mid, g in mv.groupby("model"):
        pub = g[g["published"] & (g["mass_g"] > 0) & (g["kcal_final"] > 0)]
        dens = pub["kcal_final"] / pub["mass_g"]
        implaus = 100 * float(((dens < RHO_MIN) | (dens > RHO_MAX)).mean()) if len(pub) else np.nan
        t = _log_ratios(g[g["published"]])
        if len(t) < 20:
            continue
        base = g[g["published"] & (g["gt_kcal"] >= 10) & (g["gt_mass_g"] > 0)]
        out_excl = 100 * (1 - len(t) / len(base)) if len(base) else np.nan
        vE, vM, vD = t["r_E"].var(), t["r_M"].var(), t["r_D"].var()
        cMD = t[["r_M", "r_D"]].cov().iloc[0, 1]
        sp = lambda a, b: stats.spearmanr(a, b)[0]
        out.append(
            {
                "model": mid,
                "n": len(t),
                "implausible_density_pct": implaus,
                "n_test_lowE": n_low,
                "output_excl_pct": out_excl,
                "bias_E_pct": 100 * (np.exp(t["r_E"].mean()) - 1),
                "bias_M_pct": 100 * (np.exp(t["r_M"].mean()) - 1),
                "bias_D_pct": 100 * (np.exp(t["r_D"].mean()) - 1),
                "var_E": vE,
                "share_M": vM / vE,
                "share_D": vD / vE,
                "share_2cov": 2 * cMD / vE,
                "corr_rM_rD": t[["r_M", "r_D"]].corr().iloc[0, 1],
                "atw~|rM|": sp(t["atwater_total_dev"], t["r_M"].abs()),
                "atw~|rD|": sp(t["atwater_total_dev"], t["r_D"].abs()),
                "conf~|rM|": sp(t["confidence"].map(CONF_RANK), t["r_M"].abs()),
                "conf~|rD|": sp(t["confidence"].map(CONF_RANK), t["r_D"].abs()),
                "conf~n_ingr": sp(t["confidence"].map(CONF_RANK), t["gt_n_ingr"]),
                "items~n_ingr": sp(t["n_items"], t["gt_n_ingr"]),
            }
        )
    r = pd.DataFrame(out)
    r.to_csv(OUT / "error_decomposition.csv", index=False)
    return r


def mass_slope_table(df: pd.DataFrame) -> pd.DataFrame:
    """Between-dish slope of ln predicted on ln true, for mass and energy, with bootstrap CIs. A slope
    below one means that small portions are overestimated and large ones underestimated.
    """
    out = []
    rng = np.random.default_rng(5)
    for mid, g in main_view(df).groupby("model"):
        t = _log_ratios(g[g["published"]])
        if len(t) < 30:
            continue
        x_m, y_m = np.log(t["gt_mass_g"].values), np.log(t["mass_g"].values)
        x_e, y_e = np.log(t["gt_kcal"].values), np.log(t["kcal_final"].values)

        def slope(x, y):
            return np.polyfit(x, y, 1)[0]

        bm, be = slope(x_m, y_m), slope(x_e, y_e)
        bs_m, bs_e = [], []
        for _ in range(1000):
            ix = rng.integers(0, len(t), len(t))
            bs_m.append(slope(x_m[ix], y_m[ix]))
            bs_e.append(slope(x_e[ix], y_e[ix]))
        terc = pd.qcut(t["gt_mass_g"], 3, labels=["small", "mid", "large"])
        bias_small = 100 * (np.exp(t.loc[terc == "small", "r_M"].mean()) - 1)
        bias_large = 100 * (np.exp(t.loc[terc == "large", "r_M"].mean()) - 1)
        out.append(
            {
                "model": mid,
                "n": len(t),
                "beta_M": bm,
                "beta_M_lo": np.quantile(bs_m, 0.025),
                "beta_M_hi": np.quantile(bs_m, 0.975),
                "beta_M_reverse": slope(y_m, x_m),
                "sd_ratio_M": float(np.std(y_m) / np.std(x_m)),
                "beta_E": be,
                "beta_E_lo": np.quantile(bs_e, 0.025),
                "beta_E_hi": np.quantile(bs_e, 0.975),
                "massbias_small_pct": bias_small,
                "massbias_large_pct": bias_large,
            }
        )
    r = pd.DataFrame(out)
    r.to_csv(OUT / "mass_slope.csv", index=False)
    return r


# --- Repeated runs ---


def repeated_runs_table(df: pd.DataFrame) -> pd.DataFrame:
    """Coefficient of variation of the energy estimate over repeated runs of the same dish."""
    d = df[(df["prompt"] == "shared") & df["ok"]]
    out = []
    for mid, g in d.groupby("model"):
        per = g.groupby("dish_id")["kcal_final"].agg(["count", "mean", "std"])
        per = per[(per["count"] >= 2) & (per["mean"] > 0)]
        if len(per) < 5:
            continue
        cv = 100 * per["std"] / per["mean"]
        out.append(
            {
                "model": mid,
                "n_dishes": len(per),
                "CV_median_pct": cv.median(),
                "CV_p90_pct": cv.quantile(0.9),
            }
        )
    t = pd.DataFrame(out)
    t.to_csv(OUT / "repeated_runs.csv", index=False)
    return t


def systematic_stochastic_table(df: pd.DataFrame) -> pd.DataFrame:
    """Splits the squared log error of repeated runs into a global bias, a dish-specific systematic
    part and a stochastic part (within-dish variance over runs), with bootstrap CIs.
    """
    d = df[
        (df["prompt"] == "shared") & df["ok"] & (df["gt_kcal"] >= 10) & (df["kcal_final"] > 0)
    ].copy()
    d["r"] = np.log(d["kcal_final"] / d["gt_kcal"])
    d["repeat"] = d["repeat"].astype(int)
    out = []
    rng = np.random.default_rng(29)
    att_all = df[(df["prompt"] == "shared")].assign(repeat=lambda x: x["repeat"].astype(int))
    for mid, g in d.groupby("model"):
        att = (
            att_all[(att_all["model"] == mid) & (att_all["repeat"] < 10)]
            .groupby("dish_id")["repeat"]
            .nunique()
        )
        tried10 = set(att[att >= 10].index)
        nval = (
            g[(g["repeat"] < 10) & g["dish_id"].isin(tried10)]
            .groupby("dish_id")["repeat"]
            .nunique()
        )
        k10 = set(nval[nval >= 10].index)
        k10m8 = set(nval[nval >= 8].index)
        specs = [
            ("K3_all", 3, None, 3),
            ("K10", 10, k10, 10),
            ("K3_on_K10", 3, k10, 3),
            ("K10m8", 10, k10m8, 8),
        ]
        for spec, K, dishes, min_valid in specs:
            gg = g[g["repeat"] < K]
            if dishes is not None:
                gg = gg[gg["dish_id"].isin(dishes)]
            per = gg.groupby("dish_id")["r"].agg(
                n="count", mean="mean", var=lambda x: x.var(ddof=1), msq=lambda x: (x**2).mean()
            )
            per = per[per["n"] >= min_valid]
            if len(per) < 30:
                continue
            gg = gg[gg["dish_id"].isin(per.index)]
            msq, var, mean = per["msq"].values, per["var"].values, per["mean"].values

            def shares(ix):
                tot, sto = msq[ix].mean(), var[ix].mean()
                sysm = max(tot - sto, 0.0)
                b2 = min(mean[ix].mean() ** 2, sysm)
                return b2 / tot, (sysm - b2) / tot, sto / tot

            sg, sd, ss = shares(np.arange(len(per)))
            bs = np.array([shares(rng.integers(0, len(per), len(per))) for _ in range(2000)])
            rho = stats.spearmanr(np.sqrt(var), np.abs(mean))[0]
            rho_bs = [
                stats.spearmanr(np.sqrt(var[ix]), np.abs(mean[ix]))[0]
                for ix in (rng.integers(0, len(per), len(per)) for _ in range(1000))
            ]
            gt = gg.groupby("dish_id")["gt_kcal"].first()
            mae_runs = gg.groupby("repeat")[["kcal_final", "gt_kcal"]].apply(
                lambda x: (x["kcal_final"] - x["gt_kcal"]).abs().mean()
            )
            mean_k = gg.groupby("dish_id")["kcal_final"].mean()
            gm = gg[(gg["mass_g"] > 0) & (gg["gt_mass_g"] > 0)].copy()
            dn = gm["kcal_final"] / gm["mass_g"]
            gm = gm[(dn >= RHO_MIN) & (dn <= RHO_MAX)]
            gm["r_M"] = np.log(gm["mass_g"] / gm["gt_mass_g"])
            gm["r_D"] = gm["r"] - gm["r_M"]
            cnt = gm.groupby("dish_id")["r_M"].count()
            gm = gm[gm["dish_id"].isin(cnt[cnt >= min_valid].index)]

            def sys_share(col):
                p_ = gm.groupby("dish_id")[col].agg(
                    var=lambda x: x.var(ddof=1), msq=lambda x: (x**2).mean()
                )
                return float(1 - p_["var"].mean() / p_["msq"].mean()) if len(p_) >= 30 else np.nan

            out.append(
                {
                    "model": mid,
                    "spec": spec,
                    "n_dishes": len(per),
                    "runs": K,
                    "share_systematic_M": sys_share("r_M"),
                    "share_systematic_D": sys_share("r_D"),
                    "n_dishes_MD": int(gm["dish_id"].nunique()),
                    "share_global_bias": sg,
                    "share_dish_systematic": sd,
                    "share_stochastic": ss,
                    "share_systematic": sg + sd,
                    "share_stochastic_lo": float(np.quantile(bs[:, 2], 0.025)),
                    "share_stochastic_hi": float(np.quantile(bs[:, 2], 0.975)),
                    "share_global_bias_lo": float(np.quantile(bs[:, 0], 0.025)),
                    "share_global_bias_hi": float(np.quantile(bs[:, 0], 0.975)),
                    "max_gain_logmse_K": (1 - 1 / K) * ss,
                    "rho_runSD_absSystematic": rho,
                    "rho_lo": float(np.nanquantile(rho_bs, 0.025)),
                    "rho_hi": float(np.nanquantile(rho_bs, 0.975)),
                    "MAE_single_mean": mae_runs.mean(),
                    "MAE_single_sd": mae_runs.std(ddof=1),
                    "MAE_mean_of_runs": (mean_k - gt).abs().mean(),
                }
            )
    t = pd.DataFrame(out)
    t.to_csv(OUT / "systematic_stochastic.csv", index=False)
    return t


# --- Selective prediction ---


def _tie_mean(s_sorted: np.ndarray, l_sorted: np.ndarray) -> np.ndarray:
    """Replaces the loss of tied scores with their group mean, so that the curve is the expectation over
    random tie-breaking.
    """
    _, inv, cnt = np.unique(s_sorted, return_inverse=True, return_counts=True)
    if len(cnt) == len(s_sorted):
        return l_sorted
    return (np.bincount(inv, weights=l_sorted) / cnt)[inv]


def _risk_coverage(score: np.ndarray, loss: np.ndarray, n_total: int):
    """Risk-coverage curve. Samples are ranked by increasing uncertainty score."""
    o = np.argsort(score, kind="stable")
    cum = np.cumsum(_tie_mean(score[o], loss[o])) / np.arange(1, len(o) + 1)
    cov = np.arange(1, len(o) + 1) / n_total
    return cov, cum


def reference_pool(mid: str) -> list[str]:
    """Other models used for the disagreement signal. Each API model counts once."""
    ms = [m for m in cfg()["models"] if m["role"] == "main"]
    own = next((m["id"] for m in ms if m.get("label", m["id"]) == mid), mid)
    rep = {m["id"]: m.get("label", m["id"]) for m in ms if m["id"] != own}
    paper = set(cfg()["paper_models"])
    return [v for v in rep.values() if v in paper]


def single_reference(mid: str) -> str | None:
    """Model of the pool with the lowest MAE on the labelled calibration set."""
    c = _calib_frame()
    if c.empty:
        return None
    pool = set(reference_pool(mid))
    mae = (
        c[c["model"].isin(pool)]
        .assign(ae=lambda x: (x["kcal_final"] - x["gt"]).abs())
        .groupby("model")["ae"]
        .agg(["mean", "size"])
    )
    mae = mae[mae["size"] >= 100]
    return None if mae.empty else str(mae["mean"].idxmin())


def _reldiff(a: pd.Series, b: pd.Series) -> np.ndarray:
    """Symmetric relative difference of two energy estimates."""
    return ((a - b).abs() / ((a + b) / 2 + 1)).values


def selective_signals(g: pd.DataFrame, df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Label-free uncertainty signals of one model, where larger means less certain. These are the
    self-reported confidence, the Atwater deviation, the disagreement with the pool median and with
    the single reference, and the dispersion over repeated runs.
    """
    ok = g[g["ok"] & g["kcal_raw"].notna()]
    mid = g["model"].iloc[0]
    s = {
        "confidence": ok["confidence"].map(CONF_RANK).values.astype(float),
        "atwater_dev": ok["atwater_total_dev"].values,
    }
    oth = main_view(df)
    oth = oth[oth["model"].isin(reference_pool(mid)) & oth["ok"]]
    med = oth.groupby("dish_id")["kcal_raw"].median()
    if med.notna().sum() >= 20:
        s["disagreement"] = _reldiff(ok["kcal_raw"], ok["dish_id"].map(med))
    ref = single_reference(mid)
    if ref:
        r1 = oth[oth["model"] == ref].drop_duplicates("dish_id").set_index("dish_id")["kcal_raw"]
        if r1.notna().sum() >= 20:
            s["disagree_single"] = _reldiff(ok["kcal_raw"], ok["dish_id"].map(r1))
    rep = df[(df["model"] == mid) & (df["prompt"] == "shared") & df["ok"]]
    cv = rep.groupby("dish_id")["kcal_raw"].agg(
        lambda x: x.std() / x.mean() if len(x) > 1 and x.mean() > 0 else np.nan
    )
    if cv.notna().sum() >= 20:
        s["repeat_cv"] = ok["dish_id"].map(cv).values
    return s


APE_CLIP = 5.0
RHO_MIN, RHO_MAX = 0.05, 9.0
B_SEL = 2000
LOSSES = {
    "ape": lambda e, y, p: np.minimum(np.abs(e) / y, APE_CLIP),
    "ape_clip2": lambda e, y, p: np.minimum(np.abs(e) / y, 2.0),
    "ape_noclip": lambda e, y, p: np.abs(e) / y,
    "logabs": lambda e, y, p: np.abs(np.log((np.maximum(p, 0) + 1) / (y + 1))),
    "abs_kcal": lambda e, y, p: np.abs(e),
}
LOSS_SCALE = {"abs_kcal": 1.0, "logabs": 1.0}


def _aurc_boot(S: np.ndarray, L: np.ndarray, B: int = B_SEL, seed: int = 3) -> np.ndarray:
    """Bootstrap over dishes of AURC minus the mean loss, which is the expected AURC of a random ranking."""
    rng = np.random.default_rng(seed)
    n = len(L)
    ix = rng.integers(0, n, (B, n))
    Ls, Ss = L[ix], S[ix]
    o = np.argsort(Ss, axis=1, kind="stable")
    Lo, So = np.take_along_axis(Ls, o, axis=1), np.take_along_axis(Ss, o, axis=1)
    if len(np.unique(S)) < n:
        Lo = np.vstack([_tie_mean(So[b], Lo[b]) for b in range(B)])
    cum = np.cumsum(Lo, axis=1) / np.arange(1, n + 1)
    return cum.mean(axis=1) - Ls.mean(axis=1)


def _bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values. NaN entries are ignored."""
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    idx = np.where(~np.isnan(p))[0]
    if len(idx) == 0:
        return q
    o = idx[np.argsort(p[idx], kind="stable")]
    adj = p[o] * len(o) / np.arange(1, len(o) + 1)
    q[o] = np.minimum(np.minimum.accumulate(adj[::-1])[::-1], 1.0)
    return q


def bh_selective(t: pd.DataFrame) -> pd.DataFrame:
    """Adds q_bh per loss function, with the models of the paper as one family."""
    if t.empty:
        return t
    t["q_bh"] = np.nan
    fam = t["model"].isin(cfg()["paper_models"])
    for part in (t[fam], t[~fam]):
        for _, ix in part.groupby("loss").groups.items():
            t.loc[ix, "q_bh"] = _bh(t.loc[ix, "p"].values)
    return t


def selective_prediction_table(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Selective prediction: AURC, normalised AURC and risk at 50%, 80% and 100% coverage for every
    signal and loss. Returns the table and the risk-coverage curves for the APE loss.
    """
    mn = float(cfg()["dataset"]["min_gt_kcal_for_mape"])
    out, curves = [], {}
    for mid, g in main_view(df).groupby("model"):
        ok = g[g["ok"] & g["kcal_raw"].notna()]
        if len(ok) < 10:
            continue
        keep = (ok["gt_kcal"] >= mn).values
        sig = selective_signals(g, df)
        e, y, p = ok["err_raw"].values, ok["gt_kcal"].values, ok["kcal_raw"].values
        curves[mid] = {}
        for lname, fn in LOSSES.items():
            with np.errstate(divide="ignore", invalid="ignore"):
                loss = fn(e, y, p)
            k = LOSS_SCALE.get(lname, 100.0)
            for name, sc in dict(sig, oracle=loss, random=None).items():
                m = keep.copy() if sc is None else (~np.isnan(sc) & keep)
                L = loss[m]
                if sc is None:
                    cov, risk = np.arange(1, len(L) + 1) / len(L), np.full(len(L), L.mean())
                else:
                    cov, risk = _risk_coverage(sc[m], L, int(m.sum()))
                if lname == "ape":
                    curves[mid][name] = (cov, 100 * risk)
                orc = float(np.mean(np.cumsum(np.sort(L)) / np.arange(1, len(L) + 1)))
                aurc = float(np.mean(risk))
                rho = (
                    stats.spearmanr(sc[m], L)[0]
                    if name not in ("oracle", "random")
                    else (1.0 if name == "oracle" else 0.0)
                )
                at = lambda c: float(risk[cov <= c][-1]) if (cov <= c).any() else np.nan
                d_lo = d_hi = pval = np.nan
                if name not in ("random", "oracle"):
                    diffs = _aurc_boot(sc[m], L)
                    d_lo, d_hi = (k * x for x in np.quantile(diffs, [0.025, 0.975]))
                    pval = max(
                        1.0 / B_SEL, min(1.0, 2 * min((diffs >= 0).mean(), (diffs <= 0).mean()))
                    )
                out.append(
                    {
                        "model": mid,
                        "loss": lname,
                        "signal": name,
                        "n": int(m.sum()),
                        "ref_model": single_reference(mid) if name == "disagree_single" else "",
                        "dAURC_vs_random_lo": d_lo,
                        "dAURC_vs_random_hi": d_hi,
                        "p": pval,
                        "spearman": rho,
                        "AURC": k * aurc,
                        "AURC_random": k * float(L.mean()),
                        "AURC_oracle": k * orc,
                        "nAURC": (aurc - orc) / (L.mean() - orc) if L.mean() > orc else np.nan,
                        "risk@50%": k * at(0.5),
                        "risk@80%": k * at(0.8),
                        "risk@100%": k * float(risk[-1]),
                    }
                )
    t = bh_selective(pd.DataFrame(out))
    t.to_csv(OUT / "selective_prediction.csv", index=False)
    return t, curves


# --- Calibration ---


def calibration_table(df: pd.DataFrame, B2: int = 1000) -> pd.DataFrame:
    """Scale and log-linear calibration learned on the calibration set and applied to the test split.
    CIs come from a paired bootstrap over test dishes and from a two-stage bootstrap that also
    resamples the calibration set.
    """
    c = _calib_frame()
    if c.empty:
        return pd.DataFrame()
    out = []
    tv = main_view(df)
    rng = np.random.default_rng(17)
    for mid, g in c.groupby("model"):
        if len(g) < 30:
            continue
        k = _wmedian_k(g["gt"].values, g["kcal_final"].values)
        t = tv[(tv["model"] == mid) & tv["published"] & tv["kcal_final"].notna()]
        before = t["err_final"].abs()
        after = (k * t["kcal_final"] - t["gt_kcal"]).abs()
        d = (after - before).values
        lo, hi = _boot_ci(d)
        a_ll, b_ll = _loglin_fit(g["gt"].values, g["kcal_final"].values)
        after_ll = (np.exp(a_ll) * t["kcal_final"] ** b_ll - t["gt_kcal"]).abs()
        d_ll = (after_ll - before).values
        lo_ll, hi_ll = _boot_ci(d_ll)
        lt_ = _log_ratios(t)
        lg0 = np.log(lt_["kcal_final"] / lt_["gt_kcal"])
        lg1 = a_ll + b_ll * np.log(lt_["kcal_final"]) - np.log(lt_["gt_kcal"])
        gy, gx = g["gt"].values, g["kcal_final"].values
        x, y = t["kcal_final"].values, t["gt_kcal"].values
        d2_sc, d2_ll = [], []
        for _ in range(B2):
            ic = rng.integers(0, len(gx), len(gx))
            it = rng.integers(0, len(x), len(x))
            kb = _wmedian_k(gy[ic], gx[ic])
            ab, bb = _loglin_fit(gy[ic], gx[ic])
            base_b = np.abs(x[it] - y[it]).mean()
            d2_sc.append(np.abs(kb * x[it] - y[it]).mean() - base_b)
            d2_ll.append(np.abs(np.exp(ab) * x[it] ** bb - y[it]).mean() - base_b)
        out.append(
            {
                "model": mid,
                "n_calib": len(g),
                "k": k,
                "n_test": len(t),
                "ll_a": a_ll,
                "ll_b": b_ll,
                "MAE_after_loglin": after_ll.mean(),
                "logmse_before": float((lg0**2).mean()),
                "logmse_after_loglin": float((lg1**2).mean()),
                "delta_ll": d_ll.mean(),
                "delta_ll_lo": lo_ll,
                "delta_ll_hi": hi_ll,
                "delta_ll_lo2": float(np.quantile(d2_ll, 0.025)),
                "delta_ll_hi2": float(np.quantile(d2_ll, 0.975)),
                "MAE_before": before.mean(),
                "MAE_after": after.mean(),
                "delta": d.mean(),
                "delta_lo": lo,
                "delta_hi": hi,
                "delta_lo2": float(np.quantile(d2_sc, 0.025)),
                "delta_hi2": float(np.quantile(d2_sc, 0.975)),
                "MAE_pct_before": 100 * before.mean() / t["gt_kcal"].mean(),
                "MAE_pct_after": 100 * after.mean() / t["gt_kcal"].mean(),
                "MAE_pct_after_loglin": 100 * after_ll.mean() / t["gt_kcal"].mean(),
                "bias_after": (k * t["kcal_final"] - t["gt_kcal"]).mean(),
                "wilcoxon_p": stats.wilcoxon(after, before).pvalue,
                "wilcoxon_p_ll": stats.wilcoxon(after_ll, before).pvalue,
            }
        )
    t = pd.DataFrame(out)
    if not t.empty:
        t["wilcoxon_q"], t["wilcoxon_q_ll"] = (
            _bh(t["wilcoxon_p"].values),
            _bh(t["wilcoxon_p_ll"].values),
        )
    t.to_csv(OUT / "calibration.csv", index=False)
    return t


LABEL_BUDGET_SIZES = (10, 20, 30, 50, 75, 100, 150, 200)


def label_budget_table(df: pd.DataFrame, sizes=LABEL_BUDGET_SIZES, B: int = 500) -> pd.DataFrame:
    """Label budget: test MAE after calibration on random subsets of n labelled dishes. Reports the
    median and the 5th and 95th percentiles over B draws.
    """
    c = _calib_frame()
    if c.empty:
        return pd.DataFrame()
    tv = main_view(df)
    rng = np.random.default_rng(11)
    out = []
    for mid, g in c.groupby("model"):
        t = tv[(tv["model"] == mid) & tv["published"] & tv["kcal_final"].notna()]
        if t.empty:
            continue
        base = t["err_final"].abs().mean()
        x, y = t["kcal_final"].values, t["gt_kcal"].values
        for n in sizes:
            if n > len(g):
                continue
            m_sc, m_ll = [], []
            for _ in range(B):
                s_ = g.sample(n, replace=False, random_state=int(rng.integers(1e9)))
                k = _wmedian_k(s_["gt"].values, s_["kcal_final"].values)
                a, b = _loglin_fit(s_["gt"].values, s_["kcal_final"].values)
                m_sc.append(np.abs(k * x - y).mean())
                m_ll.append(np.abs(np.exp(a) * x**b - y).mean())
            for meth, maes in (("scale", m_sc), ("loglin", m_ll)):
                out.append(
                    {
                        "model": mid,
                        "method": meth,
                        "n_calib": n,
                        "n_available": len(g),
                        "MAE_uncal": base,
                        "MAE_median": float(np.median(maes)),
                        "MAE_p05": float(np.quantile(maes, 0.05)),
                        "MAE_p95": float(np.quantile(maes, 0.95)),
                        "frac_worse_than_uncal": float(np.mean(np.array(maes) > base)),
                    }
                )
    t = pd.DataFrame(out)
    t.to_csv(OUT / "label_budget.csv", index=False)
    return t


# --- Conformal intervals ---


CONF_SEED = 20261026


def conformal_split(seed: int = CONF_SEED) -> tuple[set, set]:
    """Fixed split of the calibration dishes into a fitting half and a conformal half."""
    ids = np.array(calib_dishes())
    perm = np.random.default_rng(seed).permutation(len(ids))
    h = len(ids) // 2
    return set(ids[perm[:h]]), set(ids[perm[h:]])


def _qconf(scores: np.ndarray, a: float) -> float:
    """Conformal quantile, the ceil((n + 1)(1 - alpha))-th smallest score. Infinite when n is too small."""
    n = len(scores)
    lvl = np.ceil((n + 1) * (1 - a)) / n
    return np.inf if lvl > 1 else float(np.quantile(scores, lvl, method="higher"))


def _calibrators(gt_fit: np.ndarray, pred_fit: np.ndarray) -> dict:
    """Log-scale predictors fitted on the fitting half: no calibration, scale and log-linear."""
    k = _wmedian_k(gt_fit, pred_fit)
    a, b = _loglin_fit(gt_fit, pred_fit)
    return {
        "none": lambda x: np.log(x),
        "scale": lambda x: np.log(k * x),
        "loglin": lambda x: a + b * np.log(x),
    }


def _jackknife_plus(
    gy: np.ndarray, gx: np.ndarray, xt: np.ndarray, a: float
) -> tuple[np.ndarray, np.ndarray]:
    """Jackknife+ interval (Barber et al., 2021) with the log-linear calibrator, in log space."""
    n = len(gx)
    lx, ly, lt = np.log(gx), np.log(gy), np.log(xt)
    lo_all, hi_all = np.empty((n, len(xt))), np.empty((n, len(xt)))
    for i in range(n):
        m = np.ones(n, bool)
        m[i] = False
        b, a0 = stats.theilslopes(ly[m], lx[m])[:2]
        r_i = abs(ly[i] - (a0 + b * lx[i]))
        ft = a0 + b * lt
        lo_all[i], hi_all[i] = ft - r_i, ft + r_i
    k_hi = int(np.ceil((1 - a) * (n + 1)))
    k_lo = int(np.floor(a * (n + 1)))
    if k_hi > n or k_lo < 1:
        return np.full(len(xt), -np.inf), np.full(len(xt), np.inf)
    return np.sort(lo_all, axis=0)[k_lo - 1], np.sort(hi_all, axis=0)[k_hi - 1]


def conformal_table(df: pd.DataFrame, alphas=(0.1, 0.2), R: int = 200) -> pd.DataFrame:
    """Split conformal intervals. The calibrator is fitted on one half of the labelled dishes and the
    score |ln gt - f(pred)| is computed on the other half. Reports coverage and width on the test
    split, coverage by energy tercile and confidence level, a Mondrian variant, the distribution over
    R random splits and jackknife+.
    """
    c = _calib_frame()
    if c.empty:
        return pd.DataFrame()
    fit_ids, conf_ids = conformal_split()
    all_ids = np.array(calib_dishes())
    tv = main_view(df)
    out = []
    for mid, g in c.groupby("model"):
        t = tv[
            (tv["model"] == mid) & tv["published"] & (tv["gt_kcal"] >= 10) & (tv["kcal_final"] > 0)
        ].copy()
        gf, gc = g[g["dish_id"].isin(fit_ids)], g[g["dish_id"].isin(conf_ids)]
        if len(gf) < 30 or len(gc) < 30 or t.empty:
            continue
        cal = _calibrators(gf["gt"].values, gf["kcal_final"].values)
        yt, xt = np.log(t["gt_kcal"].values), t["kcal_final"].values
        terc_true = pd.qcut(t["gt_kcal"], 3, labels=["small", "mid", "large"]).values
        for a in alphas:
            for meth, f in cal.items():
                gcm = g if meth == "none" else gc
                s = np.abs(np.log(gcm["gt"].values) - f(gcm["kcal_final"].values))
                q = _qconf(s, a)
                ft = f(xt)
                cov = np.abs(yt - ft) <= q
                width = np.exp(ft) * (np.exp(q) - np.exp(-q))
                row = {
                    "model": mid,
                    "alpha": a,
                    "method": meth,
                    "n_fit": 0 if meth == "none" else len(gf),
                    "n_conf": len(gcm),
                    "n_test": len(t),
                    "q": q,
                    "factor": float(np.exp(q)),
                    "coverage": cov.mean(),
                    "median_width_kcal": float(np.median(width)),
                    "median_rel_halfwidth_pct": 100 * float(np.exp(q) - 1),
                }
                for lab in ("small", "mid", "large"):
                    row[f"cov_true_{lab}"] = cov[terc_true == lab].mean()
                for lvl in ("high", "medium", "low"):
                    m = (t["confidence"] == lvl).values
                    row[f"cov_{lvl}"] = cov[m].mean() if m.sum() >= 10 else np.nan
                if meth != "none":
                    edges = np.quantile(f(gf["kcal_final"].values), [1 / 3, 2 / 3])
                    bc, bt = np.digitize(f(gc["kcal_final"].values), edges), np.digitize(ft, edges)
                    covm, widm = np.zeros(len(t), bool), np.zeros(len(t))
                    for b in range(3):
                        qb = _qconf(s[bc == b], a)
                        mb = bt == b
                        covm[mb] = np.abs(yt[mb] - ft[mb]) <= qb
                        widm[mb] = np.exp(ft[mb]) * (np.exp(qb) - np.exp(-qb))
                        row[f"m_n_conf_b{b}"] = int((bc == b).sum())
                        row[f"m_n_test_b{b}"] = int(mb.sum())
                        row[f"m_factor_b{b}"] = float(np.exp(qb))
                        row[f"m_median_width_b{b}"] = (
                            float(np.median(widm[mb])) if mb.any() else np.nan
                        )
                        row[f"mcov_pred_b{b}"] = covm[mb].mean() if mb.any() else np.nan
                    row["m_edges_kcal"] = "/".join(f"{np.exp(e):.0f}" for e in edges)
                    row["mondrian_coverage"] = covm.mean()
                    row["mondrian_median_width"] = float(np.median(widm))
                    for lab in ("small", "mid", "large"):
                        row[f"mcov_true_{lab}"] = covm[terc_true == lab].mean()
                    rng = np.random.default_rng(CONF_SEED + 1)
                    covs, wids, facs = [], [], []
                    for _ in range(R):
                        perm = rng.permutation(len(all_ids))
                        fi = set(all_ids[perm[: len(all_ids) // 2]])
                        gf_r, gc_r = g[g["dish_id"].isin(fi)], g[~g["dish_id"].isin(fi)]
                        f_r = _calibrators(gf_r["gt"].values, gf_r["kcal_final"].values)[meth]
                        q_r = _qconf(
                            np.abs(np.log(gc_r["gt"].values) - f_r(gc_r["kcal_final"].values)), a
                        )
                        ft_r = f_r(xt)
                        covs.append(np.mean(np.abs(yt - ft_r) <= q_r))
                        wids.append(np.median(np.exp(ft_r) * (np.exp(q_r) - np.exp(-q_r))))
                        facs.append(np.exp(q_r))
                    row.update(
                        {
                            "rep_cov_mean": float(np.mean(covs)),
                            "rep_cov_p05": float(np.quantile(covs, 0.05)),
                            "rep_cov_p95": float(np.quantile(covs, 0.95)),
                            "rep_frac_below_target": float(np.mean(np.array(covs) < 1 - a)),
                            "rep_median_width": float(np.median(wids)),
                            "rep_factor_median": float(np.median(facs)),
                            "rep_factor_p05": float(np.quantile(facs, 0.05)),
                            "rep_factor_p95": float(np.quantile(facs, 0.95)),
                        }
                    )
                out.append(row)
            lo, hi = _jackknife_plus(g["gt"].values, g["kcal_final"].values, xt, a)
            cj = (yt >= lo) & (yt <= hi)
            out.append(
                {
                    "model": mid,
                    "alpha": a,
                    "method": "jackknife+_loglin",
                    "n_fit": len(g),
                    "n_conf": len(g),
                    "n_test": len(t),
                    "coverage": cj.mean(),
                    "median_width_kcal": float(np.median(np.exp(hi) - np.exp(lo))),
                    **{
                        f"cov_true_{lab}": cj[terc_true == lab].mean()
                        for lab in ("small", "mid", "large")
                    },
                }
            )
    r = pd.DataFrame(out)
    r.to_csv(OUT / "conformal_intervals.csv", index=False)
    return r


def conformal_draws_table(
    df: pd.DataFrame, sizes=(50, 100, 200), B: int = 500, alpha: float = 0.1
) -> pd.DataFrame:
    """Coverage of a single calibration draw of n labelled dishes, compared with the Beta distribution
    expected for a fixed predictor.
    """
    c = _calib_frame()
    if c.empty:
        return pd.DataFrame()
    from scipy.stats import beta as _beta

    tv = main_view(df)
    rng = np.random.default_rng(21)
    out = []
    for mid, g in c.groupby("model"):
        t = tv[
            (tv["model"] == mid) & tv["published"] & (tv["gt_kcal"] >= 10) & (tv["kcal_final"] > 0)
        ]
        if len(g) < 60 or t.empty:
            continue
        yt, xt = np.log(t["gt_kcal"].values), t["kcal_final"].values
        for n in [s for s in sizes if s <= len(g)] + ["all"]:
            nn = len(g) if n == "all" else n
            res = {"loglin_split": ([], []), "none_all": ([], [])}
            for _ in range(B):
                sub = g.sample(nn, replace=False, random_state=int(rng.integers(1e9)))
                h = nn // 2
                fit, conf = sub.iloc[:h], sub.iloc[h:]
                f = _calibrators(fit["gt"].values, fit["kcal_final"].values)["loglin"]
                q = _qconf(np.abs(np.log(conf["gt"].values) - f(conf["kcal_final"].values)), alpha)
                ft = f(xt)
                res["loglin_split"][0].append(np.mean(np.abs(yt - ft) <= q))
                res["loglin_split"][1].append(np.median(np.exp(ft) * (np.exp(q) - np.exp(-q))))
                q0 = _qconf(np.abs(np.log(sub["gt"].values / sub["kcal_final"].values)), alpha)
                res["none_all"][0].append(np.mean(np.abs(yt - np.log(xt)) <= q0))
                res["none_all"][1].append(np.median(xt * (np.exp(q0) - np.exp(-q0))))
            for meth, (covs, wids) in res.items():
                n_c = nn - nn // 2 if meth == "loglin_split" else nn
                covs = np.array(covs)
                l = int(np.floor((n_c + 1) * alpha))
                th = _beta(n_c + 1 - l, l) if l >= 1 else None
                out.append(
                    {
                        "model": mid,
                        "method": meth,
                        "n_calib": n,
                        "n_total": nn,
                        "n_conf": n_c,
                        "cov_mean": covs.mean(),
                        "cov_p05": np.quantile(covs, 0.05),
                        "cov_p95": np.quantile(covs, 0.95),
                        "frac_below_target": np.mean(covs < 1 - alpha),
                        "median_width": float(np.median(wids)),
                        "beta_p05": th.ppf(0.05) if th else np.nan,
                        "beta_p95": th.ppf(0.95) if th else np.nan,
                    }
                )
    r = pd.DataFrame(out)
    r.to_csv(OUT / "conformal_draws.csv", index=False)
    return r


# --- External portion information ---


def compose_vs_prompt_table(df: pd.DataFrame) -> pd.DataFrame:
    """True mass given in the prompt compared with true mass multiplied by the energy density of the
    model outside the prompt.
    """
    d = df[
        (df["repeat"] == 0)
        & df["ok"]
        & (df["kcal_final"] > 0)
        & (df["mass_g"] > 0)
        & (df["gt_kcal"] >= 10)
    ]
    out = []
    for mid, g in d.groupby("model"):
        a = g[g["prompt"] == "shared"].set_index("dish_id")
        b = g[g["prompt"] == "shared_mass"].set_index("dish_id")
        idx = a.index.intersection(b.index)
        if len(idx) < 20:
            continue
        a, b = a.loc[idx], b.loc[idx]
        rho_a = (a["kcal_final"] / a["mass_g"]).values
        rho_b = (b["kcal_final"] / b["mass_g"]).values
        ok = (rho_a > RHO_MIN) & (rho_a < RHO_MAX) & (rho_b > RHO_MIN) & (rho_b < RHO_MAX)
        a, b, rho_a, rho_b = a[ok], b[ok], rho_a[ok], rho_b[ok]
        y, M = a["gt_kcal"].values, a["gt_mass_g"].values
        e = lambda p: float(np.abs(p - y).mean())
        out.append(
            {
                "model": mid,
                "n": len(idx),
                "n_plausible": int(ok.sum()),
                "MAE_gated": e(a["kcal_final"].values),
                "MAE_prompt_mass": e(b["kcal_final"].values),
                "MAE_compose": e(rho_a * M),
                "mass_follow_pct": 100 * float(np.median(np.abs(b["mass_g"].values / M - 1))),
                "density_shift_pct": 100 * (float(np.exp(np.mean(np.log(rho_b / rho_a)))) - 1),
                "corr_massgain_densityshift": stats.spearmanr(
                    np.log(M / a["mass_g"].values), np.log(rho_b / rho_a)
                )[0],
            }
        )
    t = pd.DataFrame(out)
    t.to_csv(OUT / "compose_vs_prompt.csv", index=False)
    return t


def portion_noise_tables(
    df: pd.DataFrame, sigmas=(0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8), B: int = 100
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Accuracy needed from an external portion module. Unbiased log-normal noise is added to the true
    mass, which is multiplied by the energy density of the model. The break-even point is the
    relative mass error at which the resulting energy MAE reaches that of the raw and of the
    calibrated model output. Reads calibration.csv, so it runs after calibration_table.
    """
    tv = main_view(df)
    rng = np.random.default_rng(12)
    curve, summ = [], []
    cal = {
        r["model"]: r
        for _, r in (
            pd.read_csv(OUT / "calibration.csv").iterrows()
            if (OUT / "calibration.csv").exists()
            else []
        )
    }
    for mid, g in tv.groupby("model"):
        t = _log_ratios(g[g["published"]])
        if len(t) < 30:
            continue
        rho, M, y = (
            (t["kcal_final"] / t["mass_g"]).values,
            t["gt_mass_g"].values,
            t["gt_kcal"].values,
        )
        mae_raw = float(np.abs(t["kcal_final"].values - y).mean())
        for sg in sigmas:
            maes, pm = [], []
            for _ in range(B if sg > 0 else 1):
                Ms = M * np.exp(sg * rng.standard_normal(len(M)) - sg**2 / 2)
                maes.append(np.abs(rho * Ms - y).mean())
                pm.append(100 * np.abs(Ms - M).mean() / M.mean())
            curve.append(
                {
                    "model": mid,
                    "sigma": sg,
                    "mass_pMAE_pct": float(np.mean(pm)),
                    "MAE_kcal": float(np.mean(maes)),
                }
            )
        c = pd.DataFrame([r for r in curve if r["model"] == mid])
        rhs = float(np.mean(t["r_M"] ** 2) + 2 * np.mean(t["r_M"] * t["r_D"]))

        def cross(level):
            x, yv = c["mass_pMAE_pct"].values, c["MAE_kcal"].values
            if yv[0] >= level:
                return 0.0
            k = np.argmax(yv >= level)
            if yv[k] < level:
                return np.nan
            return float(x[k - 1] + (level - yv[k - 1]) * (x[k] - x[k - 1]) / (yv[k] - yv[k - 1]))

        mae_cal = (
            float(cal[mid]["MAE_after_loglin"])
            if mid in cal and "MAE_after_loglin" in cal[mid]
            else np.nan
        )
        vlm_mass_pmae = 100 * float(
            np.abs(t["mass_g"] - t["gt_mass_g"]).mean() / t["gt_mass_g"].mean()
        )
        at14 = float(np.interp(14.0, c["mass_pMAE_pct"], c["MAE_kcal"]))
        summ.append(
            {
                "model": mid,
                "n": len(t),
                "MAE_raw": mae_raw,
                "MAE_energy_cal": mae_cal,
                "vlm_mass_pMAE_pct": vlm_mass_pmae,
                "breakeven_sigma_analytic": np.sqrt(rhs) if rhs > 0 else 0.0,
                "breakeven_pMAE_vs_raw": cross(mae_raw),
                "breakeven_pMAE_vs_cal": cross(mae_cal) if mae_cal == mae_cal else np.nan,
                "MAE_at_sensor14pct": at14,
                "MAE_oracle": float(c.loc[c["sigma"] == 0, "MAE_kcal"].iloc[0]),
            }
        )
    cu, su = pd.DataFrame(curve), pd.DataFrame(summ)
    cu.to_csv(OUT / "portion_noise_curve.csv", index=False)
    su.to_csv(OUT / "portion_noise_breakeven.csv", index=False)
    return cu, su


# --- Latency and cost ---


def latency_cost_table(df: pd.DataFrame) -> pd.DataFrame:
    """Median and 95th-percentile latency, token counts and API cost per 1,000 images."""
    prices, power = cfg()["prices"], cfg().get("local_power_w") or {}
    out = []
    for mid, g in main_view(df).groupby("model"):
        ok = g[g["ok"]]
        lat = ok["latency_s"]
        row = {
            "model": mid,
            "family": g["family"].iloc[0],
            "lat_p50_s": lat.median(),
            "lat_p95_s": lat.quantile(0.95),
            "prompt_tok": ok["prompt_tokens"].mean(),
            "completion_tok": ok["completion_tokens"].mean(),
            "usd_per_1000": np.nan,
            "wh_per_1000": np.nan,
        }
        api = mid.split("@")[0]
        if api in prices:
            pin, pc, pout = prices[api]
            cached = ok["cached_prompt_tokens"].fillna(0)
            think = ok["thinking_tokens"].fillna(0) if "thinking_tokens" in ok else 0
            usd = (
                (ok["prompt_tokens"] - cached) * pin
                + cached * pc
                + (ok["completion_tokens"] + think) * pout
            ) / 1e6
            row["usd_per_1000"] = 1000 * usd.mean()
        if mid in power:
            row["wh_per_1000"] = 1000 * float(power[mid]) * ok["eval_s"].mean() / 3600
        out.append(row)
    t = pd.DataFrame(out)
    t.to_csv(OUT / "latency_cost.csv", index=False)
    return t


def main() -> int:
    df = load()
    analyses = (
        accuracy_table,
        macronutrient_table,
        atwater_gate_table,
        error_decomposition_table,
        mass_slope_table,
        repeated_runs_table,
        systematic_stochastic_table,
        selective_prediction_table,
        calibration_table,
        label_budget_table,
        conformal_table,
        conformal_draws_table,
        compose_vs_prompt_table,
        portion_noise_tables,
        latency_cost_table,
    )
    for analysis in analyses:
        print(analysis.__name__)
        analysis(df)
    print("tables written to", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
