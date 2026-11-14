"""Stage-12 confirmation: the final candidates on five fresh seed offsets (s12a: 3042/4042/5042,
s12b: 6042/7042), alone and pooled with their s11 run (42/1042/2042). Validation only.
B (best baseline) depends only on the fixed folds, so the gain of a pooled set is the
seed-weighted mean of the per-stage gains.

usage: python scripts/confirm.py [results_root]  -> also writes results/ladder/confirmation.csv
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import summarize  # noqa: E402

PAIRS = {"final_keep0.6": ("s11_retune", "lr_control"), "final_keep0.5": ("s11_retune", "keep0.5")}


def pooled(parts):
    t = pd.concat(parts, ignore_index=True)
    rows = []
    for rate, g in t.groupby("rate"):
        w = g["seeds"]
        rows.append(dict(rate=rate, seeds=int(w.sum()),
                         gain_fixed=(g["gain_fixed"] * w).sum() / w.sum(),
                         gain_best=(g["gain_best"] * w).sum() / w.sum()))
    return pd.DataFrame(rows).set_index("rate")


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "results"
    summarize.ROOT = root
    tabs = {s: summarize.summarise(s) for s in ["s12a_confirm", "s12b_confirm", "s11_retune"]}
    out = []
    for variant, (s11, v11) in PAIRS.items():
        fresh = [tabs[s][tabs[s]["variant"] == variant] for s in ["s12a_confirm", "s12b_confirm"]]
        old = tabs[s11][tabs[s11]["variant"] == v11]
        for label, parts in [("fresh seeds (5)", fresh), ("ladder seeds (3)", [old]), ("all (8)", fresh + [old])]:
            p = pooled(parts)
            row = {"Candidate": variant, "Seed offsets": label, "Average gain %": p["gain_fixed"].mean(),
                   **{f"Gain {int(r * 100)}%": p.loc[r, "gain_fixed"] for r in summarize.RATES},
                   "Average checkpoint gain %": p["gain_best"].mean()}
            out.append(row)
    out = pd.DataFrame(out)
    pd.set_option("display.width", 250, "display.max_columns", 20)
    print(out.round(2).to_string(index=False))
    dest = HERE.parent / "results" / "ladder"
    dest.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest / "confirmation.csv", index=False)


if __name__ == "__main__":
    main()
