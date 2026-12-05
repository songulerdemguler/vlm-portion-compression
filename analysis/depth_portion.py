"""Depth-based mass regressor on Nutrition5k and its combination with the mass reported by the model.

Usage: python3 depth_portion.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

from common import DATA_DIR, available_test_dishes, calib_dishes, read_ground_truth

BINS = np.arange(0.28, 0.43, 0.004)


def hist_feature(dish: str) -> np.ndarray:
    """Depth histogram of the central region of the image, with percentiles."""
    z = np.array(Image.open(DATA_DIR / "overhead" / dish / "depth_raw.png")).astype(float)
    nz = z[z > 0]
    z = z / 1000 if np.median(nz) < 1000 else z / 10000
    H, W = z.shape
    c = z[int(0.08 * H) : int(0.92 * H), int(0.2 * W) : int(0.8 * W)]
    c = c[(c > 0.25) & (c < 0.45)]
    h, _ = np.histogram(c, bins=BINS)
    return np.concatenate([h / 1e4, [np.percentile(c, 5), np.percentile(c, 25), np.median(c)]])


def main() -> int:
    """Energy MAE when the portion is corrected in different ways: log-linear energy calibration,
    calibrated model mass, model mass combined with the depth regressor, and the two oracle bounds
    (true mass, true energy density).
    """
    from sklearn.linear_model import LinearRegression, RidgeCV
    from sklearn.model_selection import cross_val_predict

    import evaluate as E

    gt = read_ground_truth()
    cal = [d for d in calib_dishes() if gt[d]["mass_g"] > 5]
    te = [d for d in available_test_dishes() if gt[d]["mass_g"] > 5]
    F = {d: hist_feature(d) for d in cal + te}
    Xc, yc = np.array([F[d] for d in cal]), np.log([gt[d]["mass_g"] for d in cal])
    rg = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(Xc, yc)
    cv_ln = dict(zip(cal, cross_val_predict(RidgeCV(alphas=np.logspace(-3, 3, 13)), Xc, yc, cv=5)))
    te_ln = dict(zip(te, rg.predict(np.array([F[d] for d in te]))))
    pt = np.exp(np.array([te_ln[d] for d in te]))
    yt = np.array([gt[d]["mass_g"] for d in te])
    depth_only = {
        "spearman": stats.spearmanr(pt, yt)[0],
        "mass_MAE_g": np.abs(pt - yt).mean(),
        "medAPE_pct": 100 * np.median(np.abs(pt / yt - 1)),
        "beta_M": np.polyfit(np.log(yt), np.log(pt), 1)[0],
        "mass_pMAE_pct": 100 * np.abs(pt - yt).mean() / yt.mean(),
    }
    df, c = E.main_view(E.load()), E._calib_frame()
    out = []
    for mid in df["model"].unique():
        cc = c[
            (c["model"] == mid)
            & (c["mass_g"] > 0)
            & (c["kcal_final"] > 0)
            & c["dish_id"].isin(cv_ln)
        ]
        t = df[
            (df["model"] == mid)
            & df["published"]
            & (df["mass_g"] > 0)
            & (df["kcal_final"] > 0)
            & (df["gt_kcal"] >= 10)
            & df["dish_id"].isin(te_ln)
        ]
        dens = t["kcal_final"] / t["mass_g"]
        t = t[(dens >= E.RHO_MIN) & (dens <= E.RHO_MAX)]
        if len(cc) < 30 or len(t) < 30:
            continue
        y = t["gt_kcal"].values
        rho = (t["kcal_final"] / t["mass_g"]).values
        e = lambda p: float(np.abs(p - y).mean())
        b, a = stats.theilslopes(np.log(cc["gt"].values), np.log(cc["kcal_final"].values))[:2]
        ycm = np.log([gt[d]["mass_g"] for d in cc["dish_id"]])
        l1 = LinearRegression().fit(np.log(cc["mass_g"].values)[:, None], ycm)
        l2 = LinearRegression().fit(
            np.c_[np.log(cc["mass_g"].values), cc["dish_id"].map(cv_ln).values], ycm
        )
        m_cal = np.exp(l1.predict(np.log(t["mass_g"].values)[:, None]))
        m_dep = np.exp(
            l2.predict(np.c_[np.log(t["mass_g"].values), t["dish_id"].map(te_ln).values])
        )
        out.append(
            {
                "model": mid,
                "n": len(t),
                "MAE_raw": e(t["kcal_final"].values),
                "MAE_energy_cal": e(np.exp(a) * t["kcal_final"].values ** b),
                "MAE_masscal_x_rho": e(rho * m_cal),
                "MAE_masscal_depth_x_rho": e(rho * m_dep),
                "MAE_oracle_mass": e(rho * t["gt_mass_g"].values),
                "MAE_oracle_density": e(
                    (t["gt_kcal"] / t["gt_mass_g"]).values * t["mass_g"].values
                ),
                "w_vlm": l2.coef_[0],
                "w_depth": l2.coef_[1],
                "massMAE_vlm": float(np.abs(t["mass_g"] - t["gt_mass_g"]).mean()),
                "massMAE_combined": float(np.abs(m_dep - t["gt_mass_g"].values).mean()),
            }
        )
    r = pd.DataFrame(out).sort_values("MAE_raw")
    r.to_csv(E.OUT / "depth_mass_regressor.csv", index=False)
    pd.DataFrame([depth_only]).to_csv(E.OUT / "depth_only_mass.csv", index=False)
    print("depth-only mass (300 labels, ridge):", {k: round(v, 2) for k, v in depth_only.items()})
    print(r.round(1).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
