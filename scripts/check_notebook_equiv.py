"""Check that the built notebook trains exactly like the sweep code (lab.py).
Execs the notebook's code cells up to the training cell (no CV loop, no Test), then for each
rate runs a short CV fit and a short refit with both implementations and compares.
Runs single-threaded on CPU: multi-threaded CPU reductions are not bit-deterministic (lab.py
against itself drifts by float noise that L1 sign flips and Adam amplify), while with one thread
both implementations must give bit-identical curves and weights.

usage: OMP_NUM_THREADS=1 python scripts/check_notebook_equiv.py <notebook.ipynb> [epochs]
"""
import contextlib
import io
import json
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import torch

torch.set_num_threads(1)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    nb_path = Path(sys.argv[1])
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 25
    import matplotlib
    matplotlib.use("Agg")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    ns = {"__name__": "nb"}
    with contextlib.redirect_stdout(io.StringIO()):
        for c in nb["cells"]:
            if c["cell_type"] != "code":
                continue
            s = "".join(c["source"])
            if s.lstrip().startswith("%pip"):
                continue
            if "# 1) FIVE-FOLD CV INSIDE TRAIN ONLY" in s:
                break
            exec(compile(s, "<nb>", "exec"), ns)
    import lab
    assert str(ns["device"]) == str(lab.device), (ns["device"], lab.device)
    torch = lab.torch
    torch.set_num_threads(1)  # the notebook setup cell and lab.py may have changed it
    worst = 0.0
    for rate in ns["MISSING_RATES"]:
        cfg_nb = dict(ns["CONFIGS"][rate], epochs=ns["CONFIGS"][rate]["epochs"])
        cfg_lab = lab.full_config({k: v for k, v in cfg_nb.items() if k in {**lab.BASE, **lab.DEFAULTS}})
        data = ns["make_fold_data"](rate, 2)
        m1, e1, mae1, h1 = ns["train_grape"](data, 44, cfg_nb, epochs, ns["HeldoutEvaluator"](data, rate))
        out = lab.train(data, 44, cfg_lab, epochs, evaluator=lab.Evaluator(data, rate))
        d = float(np.abs(np.array([r["Validation MAE"] for r in h1]) - out["curve_mae"]).max())
        assert e1 == out["best_epoch"] and d == 0.0, (rate, e1, out["best_epoch"], d)
        sd = out["model"].state_dict()
        pdiff = max(float((v - sd[k]).abs().max()) for k, v in m1.state_dict().items())
        assert pdiff == 0.0, pdiff
        full = ns["make_partition_data"](rate, ns["all_train_rows"], ns["independent_test_rows"])
        m3, _ = ns["fit_full_train"](full, 42, cfg_nb, epochs // 2)
        m4 = lab.train(full, 42, cfg_lab, epochs // 2)["model"]
        rdiff = max(float((v - m4.state_dict()[k]).abs().max()) for k, v in m3.state_dict().items())
        assert rdiff == 0.0, rdiff
        # the supplied evaluate_heldout_fold and the cached evaluator agree
        g, _, _, _, _ = ns["evaluate_heldout_fold"](m1, data, rate)
        assert abs(g["MAE"] - mae1) < 1e-6, (g["MAE"], mae1)
        worst = max(worst, d)
        print(f"rate {rate}: best epoch {e1}, Validation MAE {mae1:.5f}, max curve diff {d:.1e}, max weight diff cv {pdiff:.1e} refit {rdiff:.1e}", flush=True)
    print("notebook == lab.py OK, worst curve diff", worst)


if __name__ == "__main__":
    main()
