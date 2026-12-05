"""Calls made with the earlier wording of the notes instructions, and the effect of that wording.

The runner reads the prompt once at start-up, so the wording of a call is identified from its prompt
token count and not from its timestamp. The earlier wording is 66 tokens shorter.

Usage: python3 evaluate_notes.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import evaluate as E
from common import RUNS_DIR, cfg, read_jsonl

B = 2000
OLD_TOKENS = {
    "gemini-2.5-flash": 3783,
    "gemini-2.5-flash-lite": 3783,
    "gemma3:latest": 3804,
    "gemma4:latest": 3664,
}


def old_calls() -> pd.DataFrame:
    """Shared-prompt calls with a flag for the earlier wording. A call that was not parsed has no token
    count and takes the class of the nearest parsed call of the same file and model.
    """
    pm = set(cfg().get("paper_models") or [])
    keep = pm | {m["id"] for m in cfg()["models"] if m.get("label", m["id"]) in pm}
    fr = []
    for f in sorted(RUNS_DIR.glob("runs_*.jsonl")):
        if "smoke" in f.name:
            continue
        r = pd.DataFrame(read_jsonl(f))
        if r.empty:
            continue
        err = r["error"].fillna("").astype(str) if "error" in r else pd.Series("", index=r.index)
        r = r[~err.str.contains(E.INFRA_ERR, regex=True)].drop_duplicates("key", keep="first")
        r = r[r["prompt"].isin(["shared", "shared_mass"]) & r["model"].isin(keep)].copy()
        r["file"] = f.name
        fr.append(r[["file", "key", "model", "prompt", "repeat", "dish_id", "ts", "prompt_tokens"]])
    d = pd.concat(fr).reset_index(drop=True)
    d["old"] = (d["prompt"] == "shared") & (d["prompt_tokens"] == d["model"].map(OLD_TOKENS))
    t = pd.to_datetime(d["ts"])
    for (_, m), g in d[d["model"].isin(OLD_TOKENS) & (d["prompt"] == "shared")].groupby(
        ["file", "model"]
    ):
        known = g[g["prompt_tokens"].notna()]
        for i in g.index[g["prompt_tokens"].isna()]:
            if len(known):
                d.loc[i, "old"] = bool(d.loc[(t[known.index] - t[i]).abs().idxmin(), "old"])
    return d


def main() -> int:
    """Lists the calls with the earlier wording and measures, on the same dishes, the shift of the first
    run against the two later runs and the stochastic share with and without the first run.
    """
    calls = old_calls()
    calls[calls["old"]][["key", "ts"]].to_csv(E.OUT / "notes_wording_calls.csv", index=False)
    print("shared-prompt calls:", len(calls), "| earlier wording:", int(calls["old"].sum()))
    print(calls[calls["old"]].groupby(["file", "model", "repeat"]).size().to_string())
    df = E.load()
    auxf = RUNS_DIR / "aux_notes_rerun.jsonl"
    aux = pd.DataFrame(read_jsonl(auxf)) if auxf.exists() else pd.DataFrame()
    if len(aux):
        err = (
            aux["error"].fillna("").astype(str)
            if "error" in aux
            else pd.Series("", index=aux.index)
        )
        aux = aux[~err.str.contains(E.INFRA_ERR, regex=True)].drop_duplicates("key", keep="first")
        aux["model"] = aux["key"].str.split("|").str[0]
    out = []
    rng = np.random.default_rng(2026)
    for mid in OLD_TOKENS:
        g = df[(df["model"] == mid) & (df["prompt"] == "shared") & (df["repeat"] < 3)]
        cols = ["dish_id", "repeat", "ok", "kcal_raw", "mass_g"]
        runs = g[cols] if not len(aux) else pd.concat([g[cols], aux.loc[aux["model"] == mid, cols]])
        runs = runs.drop_duplicates(["dish_id", "repeat"], keep="first")
        gt = g.drop_duplicates("dish_id").set_index("dish_id")["gt_kcal"]
        row = {"model": mid}
        for col, tag in (("kcal_raw", "E"), ("mass_g", "M")):
            w = runs[runs["ok"].astype(bool) & (runs[col] > 0)].pivot_table(
                index="dish_id", columns="repeat", values=col
            )
            w = np.log(w[[0, 1, 2]].dropna())
            if tag == "E":
                w = w[gt.reindex(w.index) >= 10]
            l0, l1, l2 = w[0].values, w[1].values, w[2].values
            shift = l0 - (l1 + l2) / 2
            exc = (np.abs(l0 - l1) + np.abs(l0 - l2)) / 2 - np.abs(l1 - l2)
            bs = rng.integers(0, len(w), (B, len(w)))
            s_lo, s_hi = np.quantile(shift[bs].mean(1), [0.025, 0.975])
            e_lo, e_hi = np.quantile(exc[bs].mean(1), [0.025, 0.975])
            row.update(
                {
                    f"n_{tag}": len(w),
                    f"shift{tag}_pct": 100 * (np.exp(shift.mean()) - 1),
                    f"shift{tag}_lo": 100 * (np.exp(s_lo) - 1),
                    f"shift{tag}_hi": 100 * (np.exp(s_hi) - 1),
                    f"exc{tag}": exc.mean(),
                    f"exc{tag}_lo": e_lo,
                    f"exc{tag}_hi": e_hi,
                    f"p{tag}": float(
                        stats.wilcoxon(
                            (np.abs(l0 - l1) + np.abs(l0 - l2)) / 2, np.abs(l1 - l2)
                        ).pvalue
                    ),
                }
            )
        gg = g[g["ok"] & (g["gt_kcal"] >= 10) & (g["kcal_final"] > 0)].copy()
        gg["r"] = np.log(gg["kcal_final"] / gg["gt_kcal"])
        x = gg.pivot_table(index="dish_id", columns="repeat", values="r").dropna()

        def sto(a: np.ndarray) -> float:
            return float(a.var(axis=1, ddof=1).mean() / (a**2).mean())

        v = x[[1, 2]].values
        bs = rng.integers(0, len(x), (B, len(x)))
        sb = [sto(v[ix]) for ix in bs]
        row.update(
            {
                "n_sto": len(x),
                "sto_3": sto(x[[0, 1, 2]].values),
                "sto_new": sto(v),
                "sto_new_lo": float(np.quantile(sb, 0.025)),
                "sto_new_hi": float(np.quantile(sb, 0.975)),
            }
        )
        out.append(row)
    res = pd.DataFrame(out)
    res.to_csv(E.OUT / "notes_wording.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(res.round(3).T.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
