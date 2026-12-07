"""
Summarise a rolling-origin run (results_revision/rolling_origin/<tag>/forecasts.pkl).

* per-athlete MAE / RMSE / R2 for every method (and mode)
* across-athlete summary: mean (SD) MAE, geometric-mean MAE ratio vs persistence and vs
  the fitness-only regression with 95% bootstrap CI (resampling athletes), wins
* paired tests across athletes: Wilcoxon signed-rank on per-athlete MAE, Holm-adjusted
* per-athlete Diebold-Mariano tests on per-origin mean absolute errors (HAC variance,
  Harvey-Leybourne-Newbold correction, t(K-1) reference)
* honest model selection: at each origin the regression model with the lowest
  inner-validation MAE is chosen ("selected"), using training data only

Usage: uv run python analyze_rolling_origin.py --tag main
"""

import json
from pathlib import Path

import click
import numpy as np
import pandas as pd
from scipy import stats

ML = ["lasso", "random_forest", "xgboost", "raffle"]
PAPER_ID = {
    "0066cbd9-2072-472f-8018-2e320f0b2e99": 1, "00b8b415-0abd-42d6-ac3e-0d122ba63fc3": 2,
    "f33781e2-ed4f-416a-acf9-ce7e45e89068": 3, "f4c77db8-8ea5-43fe-b6c2-c4f0eb4b5d90": 4,
    "f4db7965-6fba-4a5f-bc5c-173f18f46a4a": 5, "f57cfdb4-60d0-44d6-8ce0-aa8028486b8c": 6,
    "f5b8bfcf-b234-42aa-8f6b-ba9a339b6088": 7, "f6de9502-3834-4f42-9e69-2f65bb40e40e": 8,
    "f7b0272c-2d40-43b2-bebb-6dd8d5ca40f8": 9, "f7de0204-86ec-4a10-93be-86d66d9e0430": 10,
    "f833a933-2128-422f-8a5d-af9292e15312": 11, "f8f34c9a-2649-497f-8e81-653e4c9712dd": 12,
    "fa83ecc3-c206-4ec2-8331-38b7d34a4291": 13, "fc6700f2-65af-4116-8e70-3c9d7c9c56d8": 14,
    "fd1a5707-9b3a-41e5-8b29-db754d4ccec8": 15, "fde35fe9-5c6c-4c46-a3af-bfcff42eef13": 16,
    "ff6f5c3f-ba34-4cbf-baf1-2fa9660fa24f": 17, "internal_1": 18,
}


def add_selected(fc: pd.DataFrame, candidates=ML, mode="level", name="selected") -> pd.DataFrame:
    """Per (athlete, origin), pick the candidate with the lowest inner-validation MAE."""
    sub = fc[fc["method"].isin(candidates) & (fc["mode"] == mode)]
    if sub.empty:
        return fc
    inner = sub.groupby(["athlete_id", "origin_id", "method"])["inner_mae"].first().reset_index()
    inner = inner.dropna(subset=["inner_mae"])
    best = inner.loc[inner.groupby(["athlete_id", "origin_id"])["inner_mae"].idxmin()]
    sel = sub.merge(best[["athlete_id", "origin_id", "method"]], on=["athlete_id", "origin_id", "method"])
    # origins without inner folds: fall back to lasso
    missing = set(map(tuple, sub[["athlete_id", "origin_id"]].drop_duplicates().to_numpy())) - set(
        map(tuple, sel[["athlete_id", "origin_id"]].drop_duplicates().to_numpy())
    )
    if missing:
        fb = sub[sub["method"].eq("lasso")]
        fb = fb[[tuple(x) in missing for x in fb[["athlete_id", "origin_id"]].to_numpy()]]
        sel = pd.concat([sel, fb])
    sel = sel.assign(selected_model=sel["method"], method=name)
    return pd.concat([fc, sel], ignore_index=True)


def per_athlete(fc: pd.DataFrame) -> pd.DataFrame:
    g = fc.assign(e=fc["y"] - fc["pred"]).groupby(["athlete_id", "key"])
    out = g.apply(
        lambda d: pd.Series(
            {
                "MAE": d["e"].abs().mean(),
                "RMSE": np.sqrt((d["e"] ** 2).mean()),
                "R2": 1 - (d["e"] ** 2).sum() / ((d["y"] - d["y"].mean()) ** 2).sum(),
                "n": len(d),
            }
        ),
        include_groups=False,
    ).reset_index()
    out["athlete"] = out["athlete_id"].map(lambda a: PAPER_ID.get(a, a[:8]))
    return out


def boot_geo_ratio(r: np.ndarray, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    lr = np.log(r)
    b = rng.choice(lr, size=(n_boot, len(lr)), replace=True).mean(axis=1)
    return np.exp(lr.mean()), np.exp(np.percentile(b, 2.5)), np.exp(np.percentile(b, 97.5))


def holm(p: pd.Series) -> pd.Series:
    order = p.sort_values()
    m = len(order)
    adj = np.maximum.accumulate([(m - i) * v for i, v in enumerate(order.to_numpy())])
    return pd.Series(np.minimum(adj, 1), index=order.index).reindex(p.index)


def dm_test(d: np.ndarray, lag: int = 1):
    """Diebold-Mariano on loss differentials d (model - reference); negative = model better."""
    d = d[~np.isnan(d)]
    K = len(d)
    if K < 4:
        return np.nan, np.nan
    dbar = d.mean()
    dc = d - dbar
    gamma = [np.sum(dc[k:] * dc[: K - k]) / K for k in range(lag + 1)]
    var = gamma[0] + 2 * sum((1 - k / (lag + 1)) * gamma[k] for k in range(1, lag + 1))
    if var <= 0:
        return np.nan, np.nan
    stat = dbar / np.sqrt(var / K)
    h = 1  # one block-ahead comparison per origin
    stat *= np.sqrt((K + 1 - 2 * h + h * (h - 1) / K) / K)
    return stat, 2 * stats.t.sf(abs(stat), df=K - 1)


def summarise(pa: pd.DataFrame, fc: pd.DataFrame, refs=("persistence", "fitness_only:level")):
    mae = pa.pivot(index="athlete", columns="key", values="MAE")
    rmse = pa.pivot(index="athlete", columns="key", values="RMSE")
    r2 = pa.pivot(index="athlete", columns="key", values="R2")
    rows = []
    for key in mae.columns:
        row = {
            "method": key,
            "MAE_mean": mae[key].mean(),
            "MAE_sd": mae[key].std(),
            "MAE_median": mae[key].median(),
            "RMSE_mean": rmse[key].mean(),
            "R2_mean": r2[key].mean(),
            "R2_median": r2[key].median(),
        }
        for ref in refs:
            ratio = (mae[key] / mae[ref]).to_numpy()
            g, lo, hi = boot_geo_ratio(ratio)
            tag = ref.split(":")[0]
            row[f"ratio_vs_{tag}"] = g
            row[f"ratio_vs_{tag}_lo"] = lo
            row[f"ratio_vs_{tag}_hi"] = hi
            row[f"wins_vs_{tag}"] = int((ratio < 1).sum())
            if key != ref:
                row[f"wilcoxon_p_vs_{tag}"] = stats.wilcoxon(mae[key], mae[ref]).pvalue
            # per-athlete DM on per-origin block losses
            better = worse = 0
            for a in fc["athlete_id"].unique():
                if key == ref:
                    break
                fa = fc[fc["athlete_id"] == a]
                lm = fa[fa["key"] == key].groupby("origin_id")["ae"].mean()
                lr = fa[fa["key"] == ref].groupby("origin_id")["ae"].mean()
                d = (lm - lr).dropna().to_numpy()
                stat, p = dm_test(d)
                if p < 0.05:
                    better += stat < 0
                    worse += stat > 0
            row[f"dm_better_vs_{tag}"] = better
            row[f"dm_worse_vs_{tag}"] = worse
        rows.append(row)
    s = pd.DataFrame(rows).set_index("method")
    for ref in refs:
        tag = ref.split(":")[0]
        col = f"wilcoxon_p_vs_{tag}"
        s[col + "_holm"] = holm(s[col].dropna()).reindex(s.index)
    return s.sort_values("MAE_mean")


@click.command()
@click.option("--tag", default="main")
def main(tag):
    d = Path("results_revision/rolling_origin") / tag
    fc = pd.read_pickle(d / "forecasts.pkl")
    for mode in ["level", "anchored", "damped"]:
        fc = add_selected(fc, ML, mode, "selected")
        fc = add_selected(fc, ML + ["fitness_only", "fitness_fatigue"], mode, "selected_all")
    fc["key"] = np.where(fc["mode"] == "-", fc["method"], fc["method"] + ":" + fc["mode"])
    fc["ae"] = (fc["y"] - fc["pred"]).abs()

    pa = per_athlete(fc)
    pa.to_csv(d / "per_athlete.csv", index=False)
    s = summarise(pa, fc)
    s.to_csv(d / "summary.csv")

    sel = fc[fc["method"] == "selected"].groupby(["mode", "selected_model"])["origin_id"].nunique()
    sel.to_csv(d / "selected_models.csv")

    # change skill: does the predicted change from the origin, y_hat(t) - y(T*), track the
    # observed change y(t) - y(T*)? The raw correlation is inflated by mean reversion
    # (climatology alone scores ~0.57), so we also report the partial correlation given
    # the climatology-implied change (mean(y_train) - y(T*)).
    clim = fc[fc["key"] == "climatology"][["athlete_id", "origin_id", "date", "pred"]]
    ch = fc.merge(clim.rename(columns={"pred": "clim"}), on=["athlete_id", "origin_id", "date"])
    ch = ch.assign(pc=ch["pred"] - ch["y_origin"], oc=ch["y"] - ch["y_origin"],
                   mr=ch["clim"] - ch["y_origin"])

    def _partial(dd):
        Z = np.c_[np.ones(len(dd)), dd["mr"]]
        r1 = dd["pc"] - Z @ np.linalg.lstsq(Z, dd["pc"], rcond=None)[0]
        r2 = dd["oc"] - Z @ np.linalg.lstsq(Z, dd["oc"], rcond=None)[0]
        return np.corrcoef(r1, r2)[0, 1] if r1.std() > 1e-9 else np.nan

    grp = ch.groupby(["athlete_id", "key"])
    raw = grp.apply(lambda dd: dd["pc"].corr(dd["oc"]), include_groups=False).unstack()
    part = grp.apply(_partial, include_groups=False).unstack()
    part.index = part.index.map(lambda a: PAPER_ID.get(a, a[:8]))
    part.sort_index().to_csv(d / "change_skill_partial_per_athlete.csv")
    cs_sum = pd.DataFrame({"median_r_raw": raw.median(), "median_r_partial": part.median(),
                           "n_partial_positive": (part > 0).sum()})
    ref = "fitness_only:level"
    for m in part.columns:
        if m != ref and part[m].notna().sum() > 5:
            ok = part[[m, ref]].dropna()
            cs_sum.loc[m, "wilcoxon_p_partial_vs_fitness_only"] = stats.wilcoxon(ok[m], ok[ref]).pvalue
    cs_sum = cs_sum.sort_values("median_r_partial", ascending=False)
    cs_sum.to_csv(d / "change_skill_summary.csv")

    # error as a function of horizon (h = days after origin)
    by_h = fc.groupby(["key", "h"])["ae"].mean().unstack(0)
    by_h.to_csv(d / "mae_by_horizon.csv")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    cols = ["MAE_mean", "MAE_sd", "MAE_median", "RMSE_mean", "R2_mean", "ratio_vs_persistence",
            "ratio_vs_persistence_lo", "ratio_vs_persistence_hi", "wins_vs_persistence",
            "wilcoxon_p_vs_persistence_holm", "dm_better_vs_persistence", "dm_worse_vs_persistence"]
    print(s[cols].round(3).to_string())
    cols = ["ratio_vs_fitness_only", "ratio_vs_fitness_only_lo", "ratio_vs_fitness_only_hi",
            "wins_vs_fitness_only", "wilcoxon_p_vs_fitness_only", "wilcoxon_p_vs_fitness_only_holm",
            "dm_better_vs_fitness_only", "dm_worse_vs_fitness_only"]
    print(s[cols].round(3).to_string())
    print(sel)
    print("change skill (corr of predicted vs observed change from origin):")
    print(cs_sum.round(3).to_string())
    print(pa.pivot(index="athlete", columns="key", values="MAE").round(1).to_string())


if __name__ == "__main__":
    main()
