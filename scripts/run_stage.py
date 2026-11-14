"""Run the 5-fold CV (Validation only, never the independent Test) for every
variant of a stage, over several seed offsets, in a process pool.

usage: python scripts/run_stage.py <stage> [--workers 60] [--threads 2] [--only name1,name2]
Results: results/<stage>/<variant>.jsonl (one line per fit) + curves/<variant>/*.npz
Resumable: fits already in the jsonl are skipped.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402  (loads the notebook protocol once, before forking)
from stages import STAGES, DEFAULT_SEEDS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "results"


def resolve(overrides, rate):
    """Values given as {rate: value} dicts are per-missing-rate settings."""
    out = {}
    for k, v in overrides.items():
        if isinstance(v, dict) and all(isinstance(x, float) for x in v):
            v = v[rate]
        out[k] = v
    return out


def _init(threads):
    lab.torch.set_num_threads(threads)


def _run(task):
    stage, name, rate, fold, seed, cfg = task
    t0 = time.time()
    rec, out = lab.run_cv_task(rate, fold, seed, cfg)
    rec.update(variant=name, stage=stage, seconds=round(time.time() - t0, 2), config=cfg)
    cdir = ROOT / stage / "curves" / name
    cdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cdir / f"r{int(rate*100):02d}_f{fold}_s{seed}.npz",
                        mae=out["curve_mae"], rmse=out["curve_rmse"], loss=out["losses"])
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--only", default="")
    ap.add_argument("--ctx", default="spawn" if str(lab.device).startswith("cuda") else "fork")
    a = ap.parse_args()
    spec = STAGES[a.stage]
    seeds = spec.get("seeds", DEFAULT_SEEDS)
    rates = spec.get("rates", lab.MISSING_RATES)
    only = set(filter(None, a.only.split(",")))
    out_dir = ROOT / a.stage
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    for name, overrides in spec["variants"]:
        if only and name not in only:
            continue
        overrides = dict(overrides)
        variant_rates = overrides.pop("_rates", rates)  # a variant may cover only some rates
        done = set()
        f = out_dir / f"{name}.jsonl"
        if f.exists():
            for line in f.read_text().splitlines():
                r = json.loads(line)
                done.add((r["rate"], r["fold"], r["seed"]))
        for rate in variant_rates:
            cfg = lab.full_config({**resolve(spec.get("base", {}), rate), **resolve(overrides, rate)})
            for s in seeds:
                for fold in range(lab.N_FOLDS):
                    if (rate, fold, s + fold) not in done:
                        tasks.append((a.stage, name, rate, fold, s + fold, cfg))
    # longest first: low missing rate = more edges, more epochs, wider model
    tasks.sort(key=lambda t: -(1 - t[2]) * t[5]["epochs"] * t[5]["hidden_dim"] * t[5]["layers"] * t[5]["n_masks"])
    print(f"{a.stage}: {len(tasks)} fits, {a.workers} workers x {a.threads} threads, device {lab.device}", flush=True)
    t0 = time.time()
    ctx = mp.get_context(a.ctx)
    with ctx.Pool(a.workers, initializer=_init, initargs=(a.threads,)) as pool:
        for i, rec in enumerate(pool.imap_unordered(_run, tasks), 1):
            with open(out_dir / f"{rec['variant']}.jsonl", "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            if i % 25 == 0 or i == len(tasks):
                print(f"[{i}/{len(tasks)}] {time.time()-t0:.0f}s last={rec['variant']} r{rec['rate']} "
                      f"f{rec['fold']} ep{rec['best_epoch']} mae{rec['GRAPE_MAE']:.4f}", flush=True)


if __name__ == "__main__":
    main()
