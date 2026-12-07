"""
Summary of the prescriptive step for the second review round (Tables 11 and 12).

Inputs: results_revision/plans/new (metric plans, 3 seeds), new_tsb42 (TSB = CTL42 - ATL7
plans), new_in_range (metric plans restricted to the range of the training history),
new/plan_checks.csv (plan_checks.py: control plans, duration seeds, TSB42 values) and the
rolling-origin MAE of RaFFLE per athlete (the yardstick).

Usage: uv run python plan_summary_round2.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from round2_prediction_checks import load, mae_table

P = Path("results_revision/plans")
SETTINGS = json.load(open("athlete_settings_new.json"))
NUMBER = {a: i + 1 for i, a in enumerate(SETTINGS)}


def runs(tag, target):
    files = list((P / tag).glob(f"*/{target}/result_seed*.json"))
    return pd.DataFrame([json.load(open(f)) for f in files])


def main():
    checks = pd.read_csv(P / "new" / "plan_checks.csv").set_index("athlete_id")
    m = runs("new", "metric").groupby("athlete_id").agg(
        plan=("expected_metric", "mean"), n_iter_max=("n_iterations", "max"),
        at_cap=("n_iterations", lambda x: int((x >= 300).sum())))
    df = checks.join(m)
    inr = runs("new_in_range", "metric")
    if len(inr):
        inr = inr.set_index("athlete_id")
        df["in_range_plan"] = inr["expected_metric"]
        df["in_range_outside"] = inr["features_outside_training_range"].map(len)
    tsb = runs("new_tsb42", "fitness_fatigue")
    if len(tsb):
        tsb = tsb.set_index("athlete_id")
        df["tsb42_plan_tsb"] = tsb["expected_tsb"]
    mae = mae_table(load("new"))["raffle"]
    df["mae_raffle"] = mae
    df["athlete"] = df.index.map(NUMBER)
    df = df.sort_values("athlete")
    ref = df["pred_actual"]

    def summary(col, outside=None):
        gain = df[col] - ref
        pct = 100 * (df[col] / ref - 1)
        ok = gain.notna()
        return {"n": int(ok.sum()), "pct_mean": pct.mean(), "pct_sd": pct.std(),
                "pct_min": pct.min(), "pct_max": pct.max(), "W_mean": gain.mean(),
                "n_gain_above_mae": int((gain[ok] > df.loc[ok, "mae_raffle"]).sum()),
                "n_positive": int((gain[ok] > 0).sum()),
                "n_outside": int((df.loc[ok, outside] > 0).sum()) if outside else np.nan}

    rows = {"Optimized plan (mean of 3 seeds)": summary("plan", "opt_outside_seed0"),
            "Optimized plan, other duration draws": summary("duration_seed_mean"),
            "Constant plan": summary("const_pred", "const_outside"),
            "Random plans (median)": summary("random_median"),
            "TSB plan": summary("tsbplan_pred")}
    if "in_range_plan" in df:
        rows["Optimized plan within training range"] = summary("in_range_plan", "in_range_outside")
    tab = pd.DataFrame(rows).T
    obs = 100 * (df["plan"] / df["observed_end"] - 1)
    extra = {"plan_vs_observed_mean": obs.mean(), "plan_vs_observed_sd": obs.std(),
             "plan_vs_observed_n_below": int((obs < 0).sum()),
             "model_minus_observed_W": (ref - df["observed_end"]).mean(),
             "mae_raffle_mean": df["mae_raffle"].mean(),
             "runs_at_cap": int(df["at_cap"].sum()),
             "opt_vs_const_W_mean": (df["plan"] - df["const_pred"]).mean(),
             "opt_beats_const": int((df["plan"] > df["const_pred"]).sum()),
             "opt_beats_random_max": int((df["plan"] > df["random_max"]).sum()),
             "duration_draw_loss_W_mean": (df["opt_seed0"] - df["duration_seed_mean"]).mean(),
             "duration_draw_loss_W_max": (df["opt_seed0"] - df["duration_seed_mean"]).max(),
             "tsb42_actual_mean": df["actual_tsb42"].mean(), "tsb42_opt_mean": df["opt_tsb42"].mean(),
             "tsb42_tsbplan_mean": df["tsbplan_tsb42"].mean(),
             "metric_plan_beats_tsb_plan": int((df["plan"] > df["tsbplan_pred"]).sum())}
    if "in_range_plan" in df:
        extra["in_range_vs_opt_W_mean"] = (df["in_range_plan"] - df["plan"]).mean()
    pd.set_option("display.width", 250)
    print(tab.round(2).to_string())
    print(json.dumps({k: round(float(v), 2) for k, v in extra.items()}, indent=1))
    tab.to_csv(P / "new" / "summary_round2.csv")
    df.to_csv(P / "new" / "per_athlete_round2.csv")

    # Table 11 rows (TSB with 42/7)
    lines = []
    for _, r in df.iterrows():
        d1 = 100 * (r.plan / r.pred_actual - 1)
        d2 = 100 * (r.tsbplan_pred / r.pred_actual - 1)
        lines.append(
            f"\\revtwo{{{r.athlete}}} & \\revtwo{{{r.observed_end:.1f}}} & \\revtwo{{{r.pred_actual:.1f}}} & "
            f"\\revtwo{{{r.actual_tsb42:.1f}}} & \\revtwo{{{r.plan:.1f} ({d1:+.1f}\\%)}} & "
            f"\\revtwo{{{r.opt_tsb42:.1f}}} & \\revtwo{{{r.tsbplan_pred:.1f} ({d2:+.1f}\\%)}} & "
            f"\\revtwo{{{r.tsbplan_tsb42:.1f}}} \\\\")
    pct1 = 100 * (df.plan / df.pred_actual - 1)
    pct2 = 100 * (df.tsbplan_pred / df.pred_actual - 1)
    lines += ["\\midrule",
              f"\\textbf{{Mean}} & & & \\revtwo{{{df.actual_tsb42.mean():.1f}}} & \\revtwo{{{pct1.mean():+.1f}\\%}} & "
              f"\\revtwo{{{df.opt_tsb42.mean():.1f}}} & \\revtwo{{{pct2.mean():+.1f}\\%}} & \\revtwo{{{df.tsbplan_tsb42.mean():.1f}}} \\\\",
              f"\\textbf{{Std}} & & & \\revtwo{{{df.actual_tsb42.std():.1f}}} & \\revtwo{{{pct1.std():.1f}\\%}} & "
              f"\\revtwo{{{df.opt_tsb42.std():.1f}}} & \\revtwo{{{pct2.std():.1f}\\%}} & \\revtwo{{{df.tsbplan_tsb42.std():.1f}}}"]
    (P / "new" / "table_rows_round2.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
