"""Per-feature Validation MAE of the final configuration vs the Mean/Median baselines (CV only).

GRAPE: per_feature_MAE of the selected checkpoint, averaged over the 8 seed offsets of the final
configuration (s11_retune/lr_control + s12a/s12b final_keep0.6) and the 5 folds.
Baselines: the supplied fold statistics (fitted on the four training folds) on the same hidden
Validation cells. Independent Test rows are never used.

usage (UBAI): python scripts/per_feature_cv.py  -> results/ladder/per_feature_cv.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lab  # noqa: E402

FEATURES = ["Cement", "Blast furnace slag", "Fly ash", "Water", "Superplasticizer",
            "Coarse aggregate", "Fine aggregate", "Age"]
RUNS = [("s11_retune", "lr_control"), ("s12a_confirm", "final_keep0.6"), ("s12b_confirm", "final_keep0.6")]


def main():
    root = HERE.parent / "results"
    recs = [json.loads(l) for s, v in RUNS for l in open(root / s / f"{v}.jsonl")]
    assert len(recs) == 8 * 25, len(recs)
    grape = {}
    for r in recs:
        grape.setdefault((r["rate"], r["fold"]), []).append(r["per_feature_MAE"])
    rows = []
    for rate in lab.MISSING_RATES:
        g_f, mean_f, med_f, n_f = [], [], [], []
        for fold in range(lab.N_FOLDS):
            ev = lab.Evaluator(lab.P["make_fold_data"](rate, fold), rate)
            t = ev.target.cpu().numpy()
            mean_err = np.abs(ev.mean_pred.cpu().numpy() - t)
            med_err = np.abs(ev.median_pred.cpu().numpy() - t)
            mean_f.append([mean_err[ev.cols == j].mean() for j in range(lab.N_FEATURES)])
            med_f.append([med_err[ev.cols == j].mean() for j in range(lab.N_FEATURES)])
            n_f.append([(ev.cols == j).sum() for j in range(lab.N_FEATURES)])
            g_f.append(np.mean(grape[(rate, fold)], axis=0))
        g, mn, md = (np.mean(x, axis=0) for x in (g_f, mean_f, med_f))
        for j, name in enumerate(FEATURES):
            b = min(mn[j], md[j])
            rows.append({"Missing rate (%)": int(rate * 100), "Feature": name,
                         "Validation cells (5 folds)": int(np.sum(n_f, axis=0)[j]),
                         "GRAPE MAE": g[j], "Mean MAE": mn[j], "Median MAE": md[j],
                         "Gain vs best baseline %": 100 * (b - g[j]) / b})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(out.round(4).to_string(index=False))
    print(out.pivot(index="Feature", columns="Missing rate (%)", values="Gain vs best baseline %")
          .loc[FEATURES].round(1).to_string())
    out.to_csv(root / "ladder" / "per_feature_cv.csv", index=False)


if __name__ == "__main__":
    main()
