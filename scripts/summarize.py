"""Summarise CV results of one or more stages (Validation only).

For each variant and missing rate, per seed offset:
  best  = mean over 5 folds of the Validation MAE at each fold's selected checkpoint
          (what the supplied CV table reports)
  fixed = mean over 5 folds of the Validation MAE at E* = rounded median of the five
          selected epochs (simulates the final refit, which trains exactly E* epochs
          and keeps the last weights) -> primary selection metric
  B     = min(fold-mean Mean MAE, fold-mean Median MAE)   (best competing baseline)
  gain  = 100 (B - G) / B ; the score is the average over the five rates.
Reported numbers are means over seed offsets (sd across seeds in brackets).

usage: python scripts/summarize.py stage1 [stage2 ...] [--per-rate] [--csv out.csv]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results"
RATES = [0.1, 0.3, 0.5, 0.7, 0.9]


def round_median(epochs):
    return max(1, int(np.floor(np.median(epochs) + 0.5)))


def load(stage):
    rows = []
    for f in sorted((ROOT / stage).glob("*.jsonl")):
        for line in f.read_text().splitlines():
            rows.append(json.loads(line))
    return pd.DataFrame(rows)


def summarise(stage):
    df = load(stage)
    out = []
    if df.empty:
        return pd.DataFrame()
    for (variant, rate), g in df.groupby(["variant", "rate"]):
        g = g.assign(base_seed=g["seed"] - g["fold"])
        per_seed = []
        for s, gs in g.groupby("base_seed"):
            if len(gs) != 5:
                continue
            e_star = round_median(gs["best_epoch"].tolist())
            fixed = []
            for _, r in gs.iterrows():
                c = np.load(ROOT / stage / "curves" / variant / f"r{int(rate*100):02d}_f{r['fold']}_s{r['seed']}.npz")
                fixed.append(float(c["mae"][min(e_star, len(c["mae"])) - 1]))
            per_seed.append(dict(best=gs["GRAPE_MAE"].mean(), best_rmse=gs["GRAPE_RMSE"].mean(),
                                 fixed=np.mean(fixed), e_star=e_star,
                                 ep_lo=gs["best_epoch"].min(), ep_hi=gs["best_epoch"].max()))
        if not per_seed:
            continue
        ps = pd.DataFrame(per_seed)
        mean_b = g.groupby("fold")["Mean_MAE"].first().mean()
        med_b = g.groupby("fold")["Median_MAE"].first().mean()
        B = min(mean_b, med_b)
        out.append(dict(stage=stage, variant=variant, rate=rate, seeds=len(ps),
                        best=ps["best"].mean(), best_sd=ps["best"].std(ddof=1) if len(ps) > 1 else np.nan,
                        fixed=ps["fixed"].mean(), fixed_sd=ps["fixed"].std(ddof=1) if len(ps) > 1 else np.nan,
                        rmse=ps["best_rmse"].mean(),
                        mean_base=mean_b, median_base=med_b, B=B,
                        gain_best=100 * (B - ps["best"].mean()) / B,
                        gain_fixed=100 * (B - ps["fixed"].mean()) / B,
                        gain_fixed_sd=(100 * (B - ps["fixed"]) / B).std(ddof=1) if len(ps) > 1 else np.nan,
                        e_star=" ".join(map(str, ps["e_star"])),
                        ep_range=f"{ps['ep_lo'].min()}-{ps['ep_hi'].max()}",
                        sec=g["seconds"].mean()))
    return pd.DataFrame(out)


def overview(tab):
    rows = []
    for (stage, variant), g in tab.groupby(["stage", "variant"], sort=False):
        if len(g) != 5:
            rows.append(dict(stage=stage, variant=variant, rates=len(g)))
            continue
        g = g.set_index("rate").loc[RATES]
        row = dict(stage=stage, variant=variant, avg_gain_fixed=g["gain_fixed"].mean(),
                   avg_gain_best=g["gain_best"].mean())
        for r in RATES:
            row[f"g{int(r*100)}"] = g.loc[r, "gain_fixed"]
        row["E*"] = " / ".join(g["e_star"].str.split().str[0])
        rows.append(row)
    return pd.DataFrame(rows).sort_values("avg_gain_fixed", ascending=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", nargs="+")
    ap.add_argument("--per-rate", action="store_true")
    ap.add_argument("--csv", default="")
    a = ap.parse_args()
    tab = pd.concat([summarise(s) for s in a.stages], ignore_index=True)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 500)
    if a.per_rate:
        print(tab.drop(columns=["stage"]).round(4).to_string(index=False))
    print(overview(tab).round(2).to_string(index=False))
    if a.csv:
        tab.to_csv(a.csv, index=False)
