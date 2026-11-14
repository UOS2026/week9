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
# s2 result (GPU): l1_m1 23.36 > huber0.1_m1 23.17 > huber0.1_m0 20.75 > mse_m1 20.61 > control 19.03
# (GPU control = CPU s1 e4000 19.04). m1 fixes 90% (-12.4 -> -0.7, E* ~90) but m0 is better at 30-50%.

# Stage 3 - weight of the kept (visible) cells in the loss: 0 = loss_mode 1, 1 = loss_mode 0.
S3_BASE = {**S2_BASE, "loss": "l1", "loss_mode": 1}
STAGES["s3_keptw"] = dict(base=S3_BASE, variants=[
    ("l1_m1_control", {}),
    ("l1_kw0.05", {"kept_weight": 0.05}),
    ("l1_kw0.15", {"kept_weight": 0.15}),
    ("l1_kw0.3", {"kept_weight": 0.3}),
    ("l1_kw0.6", {"kept_weight": 0.6}),
    ("huber0.1_kw0.15", {"loss": "huber:0.1", "kept_weight": 0.15}),
    ("huber0.1_kw0.3", {"loss": "huber:0.1", "kept_weight": 0.3}),
])
# s3 result: kw0.05 25.01 > kw0.15 24.77 > control 23.77 (s2 run 23.36: run-to-run noise ~0.4) > huber kw0.15 23.46
#   > kw0.3 23.22 > huber kw0.3 22.68 > kw0.6 21.22. Best lambda depends on the rate: 0.15-0.3 at 30-50%,
#   0.05 at 70%, 0-0.05 at 90%; 10% is flat within noise. -> per-rate lambda 0.15 (10-50%) / 0.05 (70-90%).
KW = {0.1: 0.15, 0.3: 0.15, 0.5: 0.15, 0.7: 0.05, 0.9: 0.05}

# Stage 4 - learning rate, schedule and length (10-50% still improve at 4000 epochs).
S4_BASE = {**S3_BASE, "kept_weight": KW}
STAGES["s4_lr"] = dict(base=S4_BASE, variants=[
    ("lr1e-3_control", {}),
    ("lr2e-3", {"learning_rate": 2e-3}),
    ("lr4e-3", {"learning_rate": 4e-3}),
    ("cos_lr1e-3", {"scheduler": "cosine"}),
    ("cos_lr3e-3", {"scheduler": "cosine", "learning_rate": 3e-3}),
    ("cos_lr5e-3", {"scheduler": "cosine", "learning_rate": 5e-3}),
    ("e8000_lr1e-3", {"epochs": 8000}),
    ("e8000_cos_lr3e-3", {"epochs": 8000, "scheduler": "cosine", "learning_rate": 3e-3}),
])
# s4 result: e8000 lr1e-3 27.91 > lr2e-3 27.14 ~ e8000 cos3e-3 27.12 > control 26.03 > lr4e-3 25.88
#   > cosine at 4000 epochs 24.0-25.0 (decays while still under-fitted). 10-30% still improve at 8000
#   (E* 7000-7800); 50% saturates ~3500, 70% ~1300, 90% ~100. Constant lr: max epochs only truncates.

# Stage 5 - training-edge keep probability (fraction of observed edges visible per step).
S5_BASE = {**S4_BASE, "epochs": 8000}
STAGES["s5_keep"] = dict(base=S5_BASE, variants=[
    ("keep0.7_control", {}),
    ("keep0.5", {"edge_keep_probability": 0.5}),
    ("keep0.6", {"edge_keep_probability": 0.6}),
    ("keep0.8", {"edge_keep_probability": 0.8}),
    ("keep0.9", {"edge_keep_probability": 0.9}),
])
# Stage 5b - longer / faster optimisation where 8000 epochs are not enough (10% and 30% only).
STAGES["s5b_len"] = dict(base=S5_BASE, variants=[
    ("e16000", {"epochs": 16000, "_rates": [0.1, 0.3]}),
    ("e8000_lr2e-3", {"learning_rate": 2e-3, "_rates": [0.1, 0.3]}),
    ("e16000_lr2e-3", {"epochs": 16000, "learning_rate": 2e-3, "_rates": [0.1, 0.3]}),
])
