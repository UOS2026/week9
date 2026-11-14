"""Build the Lab #9 notebook from the instructor's AILAB_w9_updated.ipynb.

Changed cells: team members, device line, model wrapper (constructor arguments exposed),
CONFIG/training cell (per-rate final settings + extended loop), two lines of the CV loop
(per-rate config). Added: §4.2 CV analysis, §4.3 improvement ladder, report placeholder.
Everything else, including the independent Test cell, stays byte-identical (asserted).

usage: python scripts/build_notebook.py <final_configs.json> <out.ipynb> [--prefinal]
  --prefinal: stop before §5 (Validation-only run: CV + refit, never Test)
"""
import copy
import hashlib
import json
import re
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "AILAB_w9_updated.ipynb"
SRC_MD5 = "27e7803490a3befddf7530999885d881"
CELLS = HERE / "nb_cells"

TEAM = """### Team Members

**Please write your student ID and name below.**

<h2><span style="color:blue">
[2021440014] [김명준] (팀장)<br> [2020440016] [김동윤]<br> [2022440126] [조명희]<br> [2024440057] [박소연]
</span></h2>"""


def src(cell):
    return "".join(cell["source"])


def set_src(cell, text):
    lines = text.split("\n")
    cell["source"] = [l + "\n" for l in lines[:-1]] + ([lines[-1]] if lines[-1] else [])


def new_cell(kind, text):
    c = {"cell_type": kind, "id": uuid.uuid4().hex[:8], "metadata": {}, "source": []}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    set_src(c, text)
    return c


def block(text, name):
    m = re.search(rf"^def {name}\(.*?(?=^def |\Z)", text, re.S | re.M)
    assert m, name
    return m.group(0).rstrip()


def main():
    cfg_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    prefinal = "--prefinal" in sys.argv
    raw = SRC.read_bytes()
    assert hashlib.md5(raw).hexdigest() == SRC_MD5, "instructor notebook changed"
    nb = json.loads(raw)
    cells = nb["cells"]
    orig = copy.deepcopy(cells)
    finder = lambda marker: [i for i, c in enumerate(cells) if marker in src(c)]

    (i_team,) = finder("### Team Members")
    set_src(cells[i_team], TEAM)

    (i_setup,) = finder('device = torch.device("cpu")')
    s = src(cells[i_setup]).replace(
        'device = torch.device("cpu")  # Editable training setting',
        'device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # Editable training setting')
    set_src(cells[i_setup], s)

    (i_wrap,) = finder("class OriginalGRAPE")
    set_src(cells[i_wrap], (CELLS / "wrapper.py").read_text(encoding="utf-8").rstrip() + "\n")

    (i_train,) = finder("CONFIG = dict(")
    configs = json.loads(cfg_path.read_text(encoding="utf-8"))
    literal = "{\n" + "".join(f"    {float(r)!r}: {json.dumps(c)},\n" for r, c in configs.items()) + "}"
    literal = literal.replace("null", "None").replace("true", "True").replace("false", "False")
    train = (CELLS / "train.py").read_text(encoding="utf-8").replace("__FINAL_CONFIGS__", literal)
    # the supplied evaluation function must stay verbatim
    assert block(train, "evaluate_heldout_fold") == block(src(orig[i_train]), "evaluate_heldout_fold")
    set_src(cells[i_train], train.rstrip() + "\n")

    (i_cv,) = finder("# 1) FIVE-FOLD CV INSIDE TRAIN ONLY")
    s = src(cells[i_cv])
    for a, b in [('fit_one_fold(data, CONFIG["train_seed"] + fold, rate)',
                  'fit_one_fold(data, CONFIGS[rate]["train_seed"] + fold, rate)'),
                 ("final_configs = {rate: copy.deepcopy(CONFIG) for rate in MISSING_RATES}",
                  "final_configs = {rate: copy.deepcopy(CONFIGS[rate]) for rate in MISSING_RATES}")]:
        assert s.count(a) == 1, a
        s = s.replace(a, b)
    set_src(cells[i_cv], s)

    (i_sec5,) = finder("## 5. Final Quantitative Evaluation")
    extra = [new_cell("markdown", (CELLS / "cv_analysis.md").read_text(encoding="utf-8").rstrip()),
             new_cell("code", (CELLS / "cv_analysis.py").read_text(encoding="utf-8").rstrip()),
             new_cell("markdown", (CELLS / "ladder.md").read_text(encoding="utf-8").rstrip()),
             new_cell("code", (CELLS / "ladder.py").read_text(encoding="utf-8").rstrip())]
    cells[i_sec5:i_sec5] = extra

    changed = {i_team, i_setup, i_wrap, i_train, i_cv}
    for i, c in enumerate(orig):
        if i not in changed:
            j = i if i < i_sec5 else i + len(extra)
            assert cells[j]["source"] == c["source"], f"cell {i} changed"

    report = HERE / "report.md"
    if report.exists():
        (i_rep,) = finder("## 6. Results Report")
        set_src(cells[i_rep], report.read_text(encoding="utf-8").rstrip())

    for c in cells:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    if prefinal:
        nb["cells"] = cells[:i_sec5 + len(extra)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", out_path, "cells", len(nb["cells"]), "prefinal" if prefinal else "full")


if __name__ == "__main__":
    main()
