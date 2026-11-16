"""Put the Results Report (scripts/report.md) into the executed notebook. Only the "## 6. Results Report"
markdown cell changes; every other cell, code output included, is copied exactly as executed.

usage: python scripts/finalize.py <executed.ipynb> <out.ipynb>
"""
import copy
import json
import sys
from pathlib import Path

inp, out = sys.argv[1:3]
root = Path(__file__).resolve().parents[1]
nb = json.load(open(inp, encoding="utf-8"))
before = copy.deepcopy(nb)
report = (root / "scripts/report.md").read_text(encoding="utf-8").rstrip("\n")
assert "⟨" not in report, "report still has placeholders"
idx = [i for i, c in enumerate(nb["cells"])
       if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("## 6. Results Report")]
assert len(idx) == 1, idx
nb["cells"][idx[0]]["source"] = report.splitlines(keepends=True)
for i, (a, b) in enumerate(zip(nb["cells"], before["cells"])):
    assert i == idx[0] or a == b, f"cell {i} changed"
assert len(nb["cells"]) == len(before["cells"])
assert any("FINAL AVERAGE MAE GAINS" in "".join(o.get("text", ""))
           for c in nb["cells"] for o in c.get("outputs", [])), "Test cell output missing"
nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
Path(out).parent.mkdir(parents=True, exist_ok=True)
json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
open(out, "a", encoding="utf-8").write("\n")
print("wrote", out, "| report cell", idx[0], "|", len(report), "chars")
