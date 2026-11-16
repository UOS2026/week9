"""Run in the existing notebook kernel: %run -i AILAB_w9_v2_save_fix.py

This only changes figure rendering. It does not train, infer, evaluate, or clear
any existing output. Re-run the three 4.5 plot cells afterwards, then save.
"""
import io
from pathlib import Path
import matplotlib.pyplot as plt
from IPython.display import Image, display
from matplotlib_inline.backend_inline import set_matplotlib_formats

# Applies also to plt.show() in the supplied mask / final evaluation cells.
# The numerical evaluation code is unchanged.
plt.rcParams["figure.dpi"] = 70
set_matplotlib_formats("jpeg", pil_kwargs={"quality": 65, "optimize": True})


def save_figure(fig, name):
    """Keep a full-quality PNG artifact; embed a compact JPEG in the notebook."""
    figure_root = Path(globals().get("FIGURE_ROOT", "results/grape_w9_v2/figures"))
    figure_root.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_root / name, dpi=120, bbox_inches="tight")
    buffer = io.BytesIO()
    fig.savefig(buffer, format="jpeg", dpi=70, bbox_inches="tight",
                facecolor="white", pil_kwargs={"quality": 65, "optimize": True})
    plt.close(fig)  # Avoid also embedding an automatic PNG copy.
    display(Image(data=buffer.getvalue(), format="jpeg"))


print("Compact figure output enabled. Re-run only 4.5A, 4.5B, and 4.5C, then save.")
print("Training, CV selection, and independent Test have not been executed by this script.")
