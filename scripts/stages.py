"""Improvement ladder (Validation only). Each stage changes one kind of setting on
top of the previous stage's winner; a change is kept only if the CV average gain
(fixed-epoch metric, mean over seed offsets) rises. Values given as {rate: value}
are per-missing-rate settings (the notebook keeps one config per rate)."""

DEFAULT_SEEDS = [42, 1042, 2042]   # fit seed = offset + fold (offset 42 = supplied notebook)

STAGES = {}

# Stage 1 - training duration (supplied: 150 epochs, still improving at the end).
STAGES["s1_epochs"] = dict(base={}, variants=[
    ("e150_supplied", {}),
    ("e500", {"epochs": 500}),
    ("e1000", {"epochs": 1000}),
    ("e2000", {"epochs": 2000}),
    ("e4000", {"epochs": 4000}),
])
# s1 result (CPU): e4000 best (avg gain fixed +19.0 vs supplied -13.1), still improving at 10-50%.
# From stage 2 on, runs use the GPU (env w9g); each stage re-runs its control on the same device.

# Stage 2 - what the loss is and which cells it is computed on.
# loss_mode 0 = all observed training cells (supplied); 1 = only the cells whose edges were dropped
# in this step (original GRAPE loss_mode=1).
S2_BASE = {"epochs": 4000}
STAGES["s2_loss"] = dict(base=S2_BASE, variants=[
    ("mse_m0_control", {}),
    ("l1_m0", {"loss": "l1"}),
    ("huber0.1_m0", {"loss": "huber:0.1"}),
    ("mix0.5_m0", {"loss": "mix:0.5"}),
    ("mse_m1", {"loss_mode": 1}),
    ("l1_m1", {"loss": "l1", "loss_mode": 1}),
    ("huber0.1_m1", {"loss": "huber:0.1", "loss_mode": 1}),
])
