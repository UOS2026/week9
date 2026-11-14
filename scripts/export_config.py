"""Write the per-rate final settings of a stage variant as JSON for build_notebook.py.
Only keys that differ from the supplied CONFIG / added-knob defaults are written.

usage: python scripts/export_config.py <stage> <variant> <out.json>
   or: python scripts/export_config.py --rates 0.1=s6_size:h128,0.3=... <out.json>
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lab  # noqa: E402
from run_stage import resolve  # noqa: E402
from stages import STAGES  # noqa: E402


def resolved(stage, variant, rate):
    spec = STAGES[stage]
    (ov,) = [o for n, o in spec["variants"] if n == variant]
    ov = dict(ov)
    rates = ov.pop("_rates", lab.MISSING_RATES)
    assert rate in rates, (stage, variant, rate)
    return lab.full_config({**resolve(spec.get("base", {}), rate), **resolve(ov, rate)})


def compact(cfg):
    ref = {**lab.BASE, **lab.DEFAULTS}
    assert cfg["conv"] == "EGSAGE"
    return {k: v for k, v in cfg.items() if k != "conv" and (v != ref[k] or k in ("epochs", "train_seed"))}


if __name__ == "__main__":
    if sys.argv[1] == "--rates":
        pick = dict(x.split("=") for x in sys.argv[2].split(","))
        out = {r: compact(resolved(*pick[str(r)].split(":"), r)) for r in lab.MISSING_RATES}
        path = Path(sys.argv[3])
    else:
        out = {r: compact(resolved(sys.argv[1], sys.argv[2], r)) for r in lab.MISSING_RATES}
        path = Path(sys.argv[3])
    path.write_text(json.dumps({str(k): v for k, v in out.items()}, indent=1) + "\n")
    print(json.dumps({str(k): v for k, v in out.items()}, indent=1))
