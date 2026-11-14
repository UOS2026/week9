"""Throughput check: ms/epoch for one rate-0.1 fit under different worker layouts.
usage: W9_DEVICE=cuda python scripts/bench.py 1,4,8,16 [threads]"""
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402


def one(args):
    threads, epochs, rate = args
    lab.torch.set_num_threads(threads)
    cfg = lab.full_config({"epochs": epochs})
    t = time.time()
    lab.run_cv_task(rate, 0, 42, cfg)
    return (time.time() - t) / epochs * 1000


if __name__ == "__main__":
    layouts = [int(x) for x in sys.argv[1].split(",")]
    threads = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    ctx = mp.get_context("spawn")
    print("device", lab.device, flush=True)
    for rate in [0.1, 0.9]:
        for workers in layouts:
            with ctx.Pool(workers) as pool:
                pool.map(one, [(threads, 5, rate)] * workers)  # warm-up (CUDA context, imports)
                t = time.time()
                ms = pool.map(one, [(threads, 300, rate)] * workers)
                wall = time.time() - t
            print(f"rate {rate} workers {workers:2d} threads {threads}: {sum(ms)/len(ms):6.1f} ms/epoch per fit, "
                  f"throughput {workers*300/wall:7.1f} epochs/s", flush=True)
