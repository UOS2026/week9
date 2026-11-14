"""Write the ladder tables read by the notebook's section 4.3 (Validation only).

results/ladder/ladder_all_variants.csv : every variant of every stage (avg + per-rate CV gain at E*)
results/ladder/ladder_steps.csv        : one row per kept step, measured on the run listed in STEPS
                                         (the next stage's control re-run where one exists, so the
                                         number is not the maximum over that stage's variants)

usage: python scripts/make_ladder.py [results_root]   (default results/ubai)
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import summarize  # noqa: E402

STAGE_ORDER = ["s1_epochs", "s2_loss", "s3_keptw", "s4_lr", "s5_keep", "s5b_len", "s6_size", "s7_grape",
               "s8_combo", "s9_reg", "s10_ema", "s11_retune",
               "s12a_confirm", "s12b_confirm"]

# (step label, stage, variant) - the run that measures exactly the kept configuration.
STEPS = [
    ("Supplied CONFIG (150 ep)", "s1_epochs", "e150_supplied"),
    ("4000 epochs", "s2_loss", "mse_m0_control"),
    ("L1 on dropped cells", "s3_keptw", "l1_m1_control"),
    ("Kept-cell weight per rate", "s4_lr", "lr1e-3_control"),
    ("8000 epochs", "s5_keep", "keep0.7_control"),
    ("Edge keep 0.6", "s5_keep", "keep0.6"),
    ("16000 ep at 10/30%", "s6_size", "size_control"),
    ("Hidden/edge dim 128", "s8_combo", "h128_control"),
    ("PReLU + edge_mode 3", "s8_combo", "h128_prelu_em3"),
    ("EMA 0.999", "s10_ema", "ema_control"),
    ("lr 2e-3 at 30-70%", "s11_retune", "lr_control"),
]


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "results" / "ubai"
    summarize.ROOT = root
    stages = [s for s in STAGE_ORDER if (root / s).is_dir()]
    tab = pd.concat([summarize.summarise(s) for s in stages], ignore_index=True)
    rows = []
    for (stage, variant), g in tab.groupby(["stage", "variant"], sort=False):
        g = g.set_index("rate")
        row = {"Stage": stage, "Variant": variant, "Rates run": len(g)}
        full = len(g) == 5
        row["Average gain %"] = g["gain_fixed"].mean() if full else float("nan")
        for r in summarize.RATES:
            row[f"Gain {int(r * 100)}%"] = g["gain_fixed"].get(r, float("nan"))
        row["Average checkpoint gain %"] = g["gain_best"].mean() if full else float("nan")
        row["E* (offset 42)"] = " / ".join(g["e_star"].str.split().str[0].reindex(
            [r for r in summarize.RATES if r in g.index]))
        rows.append(row)
    all_variants = pd.DataFrame(rows)
    all_variants["Stage"] = pd.Categorical(all_variants["Stage"], STAGE_ORDER, ordered=True)
    all_variants = all_variants.sort_values(["Stage", "Average gain %"], ascending=[True, False])

    steps = []
    for label, stage, variant in STEPS:
        hit = all_variants[(all_variants["Stage"] == stage) & (all_variants["Variant"] == variant)]
        if len(hit) != 1 or hit["Rates run"].iloc[0] != 5:
            print(f"skip step {label!r}: {stage}/{variant} not complete")
            continue
        h = hit.iloc[0]
        steps.append({"Step": label, "Run": f"{stage}/{variant}", "Average gain %": h["Average gain %"],
                      **{f"Gain {int(r * 100)}%": h[f"Gain {int(r * 100)}%"] for r in summarize.RATES}})
    steps = pd.DataFrame(steps)

    out = HERE.parent / "results" / "ladder"
    out.mkdir(parents=True, exist_ok=True)
    all_variants.to_csv(out / "ladder_all_variants.csv", index=False)
    steps.to_csv(out / "ladder_steps.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_rows", 200)
    print(steps.round(2).to_string(index=False))
    print(f"{len(all_variants)} variants -> {out}")


if __name__ == "__main__":
    main()
