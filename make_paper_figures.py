"""
Figures for the revised paper, in the style of the original figures
(seaborn-v0_8-paper, blue #095aaa target, green #698e5e predictions/test data,
purple #7a6fa1 extra series, red #d21f3c lab values). Written to paper_TeX/.

Usage: uv run python make_paper_figures.py [scheme forecasts metric shap plans]
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.cycling.pipeline import hr_percentile, load_cache, performance_metric

OUT = Path("figures")
OUT.mkdir(exist_ok=True)
BLUE, GREEN, PURPLE, RED, LILAC = "#095aaa", "#698e5e", "#7a6fa1", "#d21f3c", "#885cb1"
SETTINGS = json.load(open("athlete_settings_new.json"))
NUMBER = {a: i + 1 for i, a in enumerate(SETTINGS)}  # athlete numbers used in the paper
RUN = Path("results_revision/rolling_origin/new")
plt.style.use("seaborn-v0_8-paper")


def athlete_target(athlete_id):
    from rolling_origin_evaluation import athlete_data
    _, y, _ = athlete_data(athlete_id, settings=SETTINGS)
    return y


def scheme():
    """Rolling-origin evaluation (top) and inner validation for tuning (bottom)."""
    a = "c87ad85c-c55c-4a95-8171-e5d78a9a92fb"
    y = athlete_target(a)
    y = y.reindex(pd.date_range(y.index.min(), y.index.max()))
    T = y.index[0] + pd.Timedelta(days=182 + 28 * 10)
    d = pd.Timedelta
    fig, ax = plt.subplots(2, 1, figsize=(6.8, 4), dpi=300, sharex=True)

    def panel(axis, train_end, title, unused_after=None):
        axis.axvspan(y.index[0], train_end, color="grey", alpha=0.3, lw=0, hatch="....")
        axis.axvspan(train_end, train_end + d(days=28), color="#000000", fill=0, lw=1,
                     alpha=0.7, hatch="////")
        axis.axvspan(train_end + d(days=28), train_end + d(days=56), color=GREEN,
                     alpha=0.3, lw=0)
        if unused_after is not None:
            axis.axvspan(unused_after, y.index[-1], color="#000000", fill=0, lw=1, alpha=0.7)
        axis.plot(y.index, y.values, color=BLUE, linewidth=0.5)
        axis.set_ylabel("Performance (W)")
        axis.set_title(title)

    panel(ax[0], T, "Rolling-origin evaluation (one forecast origin)")
    panel(ax[1], T - d(days=56), "Inner validation for hyperparameter tuning (one fold)",
          unused_after=T)
    ax[1].set_xlabel("Date")
    ax[1].set_xlim(y.index[0], y.index[-1])
    for axis in ax:
        axis.axvline(T, color="black", linewidth=1)
    ax[0].annotate("origin", (T, ax[0].get_ylim()[1]), xytext=(2, -10),
                   textcoords="offset points", fontsize=7)
    plt.tight_layout()
    plt.savefig(OUT / "rolling_origin.png")
    plt.close()


def forecasts(athletes=("c87ad85c-c55c-4a95-8171-e5d78a9a92fb",
                        "18546aba-f368-4000-a131-a78c090038bc")):
    fc = pd.read_pickle(RUN / "forecasts.pkl")
    for a in athletes:
        f = fc[fc["athlete_id"] == a]
        obs = f.drop_duplicates("date").set_index("date")["y"].sort_index()
        obs = obs.reindex(pd.date_range(obs.index.min(), obs.index.max()))
        fig, ax = plt.subplots(figsize=(6.8, 2.6), dpi=300)
        ax.plot(obs.index, obs.values, color=BLUE, label="Observed")
        for i, (key, color, ls, lab) in enumerate([
            (("raffle", "level"), GREEN, "--", "RaFFLE predictions"),
            (("persistence", "-"), PURPLE, ":", "Persistence (last value)"),
        ]):
            sub = f[(f["method"] == key[0]) & (f["mode"] == key[1])]
            for j, (_, blk) in enumerate(sub.groupby("origin_id")):
                blk = blk.sort_values("date")
                ax.plot(blk["date"], blk["pred"], color=color, linestyle=ls,
                        label=lab if j == 0 else None)
        for o in f["origin"].unique():
            ax.axvline(o, color="grey", linewidth=0.5, alpha=0.6)
        ax.set_ylabel("Performance (W)")
        ax.set_xlabel("Date")
        ax.set_title(f"Rolling-origin forecasts for Athlete {NUMBER[a]}")
        ax.legend(loc="upper left", fontsize=7)
        plt.tight_layout()
        plt.savefig(OUT / f"forecasts_athlete{NUMBER[a]}.png")
        plt.close()


def metric_validation():
    """Fig. 9: metric (fixed extraction) around the lab tests, durations and efforts."""
    lab = pd.read_csv("results/validation/lactate_tests.csv", parse_dates=["date"])
    for j, (a, tests) in enumerate(lab.groupby("athlete_id", sort=False)):
        cache = load_cache(a)
        y, n = performance_metric(cache["efforts"], hr_percentile(cache, 60), return_counts=True)
        tests = tests.sort_values("date")
        rng = pd.date_range(tests["date"].iloc[0] - pd.Timedelta(days=35),
                            tests["date"].iloc[-1] + pd.Timedelta(days=7))
        w = cache["workouts"]
        dur = (w["rows"] / 3600).groupby(w["date"]).sum().reindex(rng)
        fig, ax = plt.subplots(2, 1, figsize=(6.8, 3), dpi=300, sharex=True)
        ax[0].grid(True)
        ax[0].plot(rng, y.reindex(rng).values, color=BLUE, linewidth=1)
        axy = ax[0].twinx()
        axy.grid(False)
        axy.scatter(tests["date"], tests["power_lt1"], color=RED, zorder=5, s=10)
        axy.set_ylabel("LT1 Power (W)", color=RED)
        axy.set_ylim(axy.get_ylim()[0] * 0.9, axy.get_ylim()[1] * 1.1)
        ax[0].set_ylabel("Performance (W)", color=BLUE)
        ax[0].set_title(f"Analysis of metric (V{j + 1})")
        ax[1].grid(True)
        ax[1].bar(rng, dur.values, width=1, color=GREEN, zorder=3)
        axy = ax[1].twinx()
        axy.plot(rng, n.reindex(rng).values, color=LILAC, linewidth=1, zorder=5)
        axy.axhline(120, color=LILAC, linewidth=0.7, linestyle=":")
        axy.set_ylabel("Number of efforts", color=LILAC)
        ax[1].set_ylabel("Duration (hours)", color=GREEN)
        ax[1].set_xticks([tests["date"].iloc[0] - pd.Timedelta(days=28)] + list(tests["date"]))
        ax[1].set_xticklabels(["test 1 - 28d"] + [f"test {i + 1}" for i in range(len(tests))])
        plt.tight_layout()
        plt.savefig(OUT / f"metric_v{j + 1}.png")
        plt.close()


def shap_figures(n_days=200):
    """Figs. 5-6: SHAP (Lasso, RF, XGBoost) and RaFFLE importance, pooled over athletes
    with the same number of days per athlete (so long records do not dominate)."""
    import ast

    import shap
    from matplotlib.colors import LinearSegmentedColormap
    from sklearn.preprocessing import MinMaxScaler

    from rolling_origin_evaluation import athlete_data
    from src.cycling.evaluation import model_specs
    from src.cycling.pipeline import FEATURE_COLUMNS

    fc = pd.read_pickle(RUN / "forecasts.pkl")
    specs = {sp.name: sp for sp in model_specs(["lasso", "random_forest", "xgboost", "raffle"])}
    shap_vals = {m: [] for m in ["lasso", "random_forest", "xgboost"]}
    feats, importances = [], []
    for a in SETTINGS:
        X, y, _ = athlete_data(a, settings=SETTINGS)
        X = X.loc[y.index, FEATURE_COLUMNS]
        days = X.sample(n=min(n_days, len(X)), random_state=0).index
        scaled = MinMaxScaler(feature_range=(-1, 1)).fit_transform(X.loc[days])
        feats.append(pd.DataFrame(scaled, columns=FEATURE_COLUMNS))
        last = fc[(fc["athlete_id"] == a) & (fc["mode"] == "level")]
        last = last[last["origin_id"] == last["origin_id"].max()]
        for name in ["lasso", "random_forest", "xgboost", "raffle"]:
            raw = last.loc[last["method"] == name, "params"].iloc[0]
            params = ast.literal_eval(raw.split(" phi=")[0])
            model = specs[name].make(**params)
            if name == "raffle":
                model.fit(X.to_numpy(), y.to_numpy())
                imp = np.asarray(model.feature_importances_).ravel()
                importances.append(imp / imp.sum())
                continue
            model.fit(X, y)
            if name == "lasso":
                scaler, lasso = model[0], model[1]
                expl = shap.LinearExplainer(lasso, scaler.transform(X))
                sv = expl.shap_values(scaler.transform(X.loc[days]))
            else:
                sv = shap.TreeExplainer(model).shap_values(X.loc[days])
            shap_vals[name].append(np.asarray(sv))
    feats = pd.concat(feats, ignore_index=True)
    cmap = LinearSegmentedColormap.from_list("custom_diverging", [BLUE, "#f2f2f2", RED])
    titles = {"lasso": "Lasso", "random_forest": "Random Forest", "xgboost": "XGBoost"}
    plt.style.use("default")
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12})
    for name, vals in shap_vals.items():
        expl = shap.Explanation(values=np.concatenate(vals), data=feats.values,
                                feature_names=FEATURE_COLUMNS)
        plt.figure(figsize=(8, 4))
        shap.plots.beeswarm(expl, max_display=len(FEATURE_COLUMNS), show=False,
                            plot_size=None, color_bar_label="Feature Value", color=cmap,
                            alpha=1.0)
        for c in plt.gca().collections:
            c.set_sizes([12])
        plt.title(f"Feature Importance: {titles[name]}")
        plt.tight_layout()
        plt.savefig(OUT / f"shap_{name}.png", dpi=300, bbox_inches="tight")
        plt.close()
    imp = pd.Series(np.mean(importances, axis=0), index=FEATURE_COLUMNS).sort_values()
    plt.figure(figsize=(8, 4))
    plt.barh(imp.index, imp.values, color=BLUE, edgecolor="black")
    plt.xlabel("Relative Importance (RSS Reduction)")
    plt.title("Feature Importance: RaFFLE")
    plt.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(OUT / "feature_importance_raffle.png", dpi=300, bbox_inches="tight")
    plt.close()
    plt.style.use("seaborn-v0_8-paper")


def efforts_figure(athlete="internal_1", workout=391, minute=12, hr_rest=50, hw=15, min_power=80):
    """Fig. 2 (bottom): the one-minute efforts (5:00-60:00) of the workout in the top
    panel, corrected to HR_target. Efforts outside the HR range or with power <= 80 W
    are shown as open circles and are not used."""
    cache = load_cache(athlete)
    hr_t = hr_percentile(cache, 60)
    e = cache["efforts"]
    e = e[e["workout"] == workout]
    # for clarity every sixth minute (with the highlighted one) and the minutes not used
    out_of_range = ~e["heart_rate"].between(hr_t - hw, hr_t + hw) | (e["power"] <= min_power)
    e = e[(e["minute"] % 6 == minute % 6) | out_of_range]
    used = e["heart_rate"].between(hr_t - hw, hr_t + hw) & (e["power"] > min_power)
    fig, ax = plt.subplots(figsize=(6.2, 3.0), dpi=300)
    hr_line = np.array([hr_rest, 180])
    for _, r in e[used].iterrows():
        slope = r["power"] / (r["heart_rate"] - hr_rest)
        ax.plot(hr_line, slope * (hr_line - hr_rest), color="grey", lw=0.5, ls="--", alpha=0.5)
    corrected = e["power"] * (hr_t - hr_rest) / (e["heart_rate"] - hr_rest)
    ax.scatter(e.loc[used, "heart_rate"], e.loc[used, "power"], color="grey", s=25, alpha=0.7, zorder=3)
    ax.scatter(e.loc[~used, "heart_rate"], e.loc[~used, "power"], facecolors="none",
               edgecolors="grey", s=25, zorder=3)
    ax.scatter(np.full(used.sum(), hr_t), corrected[used], color="black", marker="x", s=30, lw=1.0, zorder=4)
    sel = e[e["minute"] == minute].iloc[0]
    slope = sel["power"] / (sel["heart_rate"] - hr_rest)
    ax.plot(hr_line, slope * (hr_line - hr_rest), color=GREEN, lw=0.8, ls="--", alpha=0.8)
    ax.scatter(sel["heart_rate"], sel["power"], color=GREEN, marker="*", s=120, zorder=5)
    ax.scatter(hr_t, slope * (hr_t - hr_rest), color=GREEN, marker="x", s=30, lw=1.2, zorder=6)
    ax.axvline(hr_t, color="grey", lw=1)
    for x in (hr_t - hw, hr_t + hw):
        ax.axvline(x, color=RED, lw=1, ls=":")
    ax.set_xlim(hr_rest, 180)
    ax.set_ylim(0, 250)
    ax.set_xlabel("Heart Rate (BPM)")
    ax.set_ylabel("Power (W)")
    plt.tight_layout()
    plt.savefig(OUT / "efforts.png")
    plt.close()


def plan_figure(athlete_id, tag="new"):
    """Fig. 7: optimized plan (Plan.plot, as in the first version) and the observed metric,
    the model prediction for the actual training and for the planned training."""
    import sys as _sys
    _sys.path.insert(0, "src/cycling")
    from run_plans import setup

    summary = pd.read_csv(Path("results_revision/plans") / tag / "summary_per_athlete.csv")
    seed = int(summary.set_index("athlete_id").loc[athlete_id, "best_seed"])
    saved = pd.read_pickle(Path("results_revision/plans") / tag / athlete_id / "metric" / f"plan_seed{seed}.pkl")
    plan, X_plan = saved["plan"], saved["X_plan"]
    plan.plot(path=OUT)  # writes training_plan_<id>.png in the original style
    model, scaler, athlete, features, X_train, dates, info = setup(athlete_id, SETTINGS)
    from rolling_origin_evaluation import athlete_data
    from src.cycling.pipeline import FEATURE_COLUMNS
    X, y, _ = athlete_data(athlete_id, settings=SETTINGS)
    window = pd.date_range(dates[-1] - pd.Timedelta(days=111), dates[-1])
    obs = y.reindex(window)
    pred_actual = model.predict(X.loc[window, FEATURE_COLUMNS].to_numpy())
    pred_plan = model.predict(X_plan[FEATURE_COLUMNS].to_numpy())
    plt.figure(figsize=(6.8, 2.5), dpi=300)
    plt.plot(window, obs.values, label="Observed performance metric", color=BLUE, linewidth=1)
    plt.plot(window, pred_actual, label="Predicted performance metric (actual training)",
             color=GREEN, linewidth=1, linestyle="dashed")
    plt.plot(dates, pred_plan, label="Predicted performance metric (optimized plan)", color=PURPLE, linewidth=2)
    plt.axvline(dates[0], color="grey", linewidth=0.7)
    plt.xticks([dates[-1] - pd.Timedelta(days=84), dates[-1] - pd.Timedelta(days=56),
                dates[-1] - pd.Timedelta(days=28)], ["day 28", "day 56", "day 84"])
    plt.xlim(window[0], window[-1])
    plt.ylabel(r"$\mathrm{PO@HR_{target}}$ (W)")
    plt.legend(loc="upper left", fontsize=7)
    plt.grid()
    plt.tight_layout()
    plt.savefig(OUT / f"predicted_performance_plan_athlete{NUMBER[athlete_id]}.png")
    plt.close()


def website_figure(athlete_id="3a2073f0-c882-46b5-a907-f28b67246e78", tag="new", weeks_before=24,
                   plan_end=None, plan_dir=None):
    """Overview figure for the website: performance metric, model prediction for the actual
    training and for the optimized plan (top), and weekly training load (bottom)."""
    import sys as _sys
    _sys.path.insert(0, "src/cycling")
    from run_plans import setup
    from rolling_origin_evaluation import athlete_data
    from src.cycling.pipeline import FEATURE_COLUMNS, daily_training, load_cache

    out = Path("results_revision/website")
    out.mkdir(parents=True, exist_ok=True)
    settings = SETTINGS
    if plan_end is not None:  # plan in another 8-week window (model trained before it)
        settings = {athlete_id: dict(SETTINGS[athlete_id])}
        settings[athlete_id]["date_range"] = [SETTINGS[athlete_id]["date_range"][0], plan_end]
    if plan_dir is None:
        summary = pd.read_csv(Path("results_revision/plans") / tag / "summary_per_athlete.csv")
        seed = int(summary.set_index("athlete_id").loc[athlete_id, "best_seed"])
        plan_file = Path("results_revision/plans") / tag / athlete_id / "metric" / f"plan_seed{seed}.pkl"
    else:
        plan_file = Path(plan_dir) / athlete_id / "metric" / "plan_seed0.pkl"
    saved = pd.read_pickle(plan_file)
    plan, X_plan = saved["plan"], saved["X_plan"]
    model, scaler, athlete, features, X_train, dates, info = setup(athlete_id, settings)
    X, y, consts = athlete_data(athlete_id, settings=SETTINGS)
    start = dates[0] - pd.Timedelta(weeks=weeks_before)
    window = pd.date_range(start, dates[-1])
    obs = y.reindex(window)
    pred_actual = pd.Series(model.predict(X.loc[dates, FEATURE_COLUMNS].to_numpy()), index=dates)
    pred_plan = pd.Series(model.predict(X_plan[FEATURE_COLUMNS].to_numpy()), index=dates)
    daily = daily_training(load_cache(athlete_id), consts["ftp"], consts["lt1_hr"])
    weekly_actual = daily["tss"].reindex(window).fillna(0).resample("7D", origin=start).sum()
    weekly_plan = pd.Series(plan.tss, index=dates).resample("7D", origin=dates[0]).sum()

    plt.style.use("seaborn-v0_8-paper")
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
                         "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10})
    fig, ax = plt.subplots(2, 1, figsize=(10, 5.6), dpi=300, sharex=True,
                           gridspec_kw={"height_ratios": [2.2, 1]})
    for a in ax:
        a.axvspan(dates[0], dates[-1], color=PURPLE, alpha=0.08, lw=0)
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", alpha=0.4)
    ax[0].plot(obs.index, obs.values, color=BLUE, lw=2, label="Measured performance")
    ax[0].plot(pred_actual.index, pred_actual.values, color=GREEN, lw=1.8, ls="--",
               label="Predicted, with the training that was done")
    ax[0].plot(pred_plan.index, pred_plan.values, color=PURPLE, lw=2.8,
               label="Predicted, with the optimized plan")
    ax[0].set_ylabel("Performance (W)")
    ax[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=9.5)
    ax[0].text(dates[0] + (dates[-1] - dates[0]) / 2, ax[0].get_ylim()[1], "8-week training plan",
               ha="center", va="top", color=PURPLE, fontsize=11)
    # before the plan: one bar per week; during the plan: training done and plan side by side
    in_plan = weekly_actual.index >= dates[0]
    ax[1].bar(weekly_actual.index[~in_plan] + pd.Timedelta(days=1), weekly_actual.values[~in_plan],
              width=pd.Timedelta(days=5), color="#b3b3b3", align="edge", label="Training done")
    ax[1].bar(weekly_actual.index[in_plan] + pd.Timedelta(hours=12), weekly_actual.values[in_plan],
              width=pd.Timedelta(days=3), color="#b3b3b3", align="edge")
    ax[1].bar(weekly_plan.index + pd.Timedelta(days=3, hours=12), weekly_plan.values,
              width=pd.Timedelta(days=3), color=PURPLE, align="edge", label="Optimized plan")
    ax[1].set_ylabel("Weekly load (TSS)")
    ax[1].set_ylim(0, 1.3 * max(weekly_actual.max(), weekly_plan.max()))
    ax[1].legend(loc="upper left", frameon=False, ncol=2)
    ax[1].set_xlim(start, dates[-1] + pd.Timedelta(days=7))
    fig.tight_layout()
    for ext in ["png", "svg"]:
        fig.savefig(out / f"cycling_training_plans_overview_athlete{NUMBER[athlete_id]}.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    todo = sys.argv[1:] or ["scheme", "forecasts", "metric"]
    if "scheme" in todo:
        scheme()
    if "forecasts" in todo:
        forecasts()
    if "metric" in todo:
        metric_validation()
    if "shap" in todo:
        shap_figures()
    if "website" in todo:
        i = todo.index("website")
        website_figure(todo[i + 1]) if len(todo) > i + 1 else website_figure()
    if "efforts" in todo:
        efforts_figure()
    if "plan" in todo:
        plan_figure(sys.argv[sys.argv.index("plan") + 1])
