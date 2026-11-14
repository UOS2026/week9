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
# s5 result: keep 0.6 28.13 > 0.5 27.82 > 0.7 control 27.74 (s4 run 27.91) > 0.8 26.90 > 0.9 24.25;
#   0.5-0.7 within noise per rate -> keep 0.6 for all rates.
# s5b result (10% / 30%): e16000 68.33 / 45.59, e16000 lr2e-3 68.37 / 45.90, e8000 lr2e-3 65.34 / 45.63,
#   control e8000 63.70-64.24 / 44.12-44.97. 10% still improves at 16000 (E* 14-15.7k).
EPOCHS = {0.1: 16000, 0.3: 16000, 0.5: 8000, 0.7: 8000, 0.9: 8000}

# Stage 6 - model size (+ 32000 epochs for 10%). Stage 7 runs in parallel on the same base and
# changes GRAPE layer options; the combination of both winners is re-checked as stage 8's control.
S6_BASE = {**S5_BASE, "edge_keep_probability": 0.6, "epochs": EPOCHS}
STAGES["s6_size"] = dict(base=S6_BASE, variants=[
    ("size_control", {}),
    ("h128", {"hidden_dim": 128, "edge_dim": 128}),
    ("h32", {"hidden_dim": 32, "edge_dim": 32}),
    ("layers2", {"layers": 2}),
    ("layers4", {"layers": 4}),
    ("decoder2", {"impute_hiddens": [64, 64]}),
    ("e32000", {"epochs": 32000, "_rates": [0.1]}),
])
# Stage 7 - options of the upstream GRAPE layers (get_gnn / EGraphSage / MLPNet arguments).
STAGES["s7_grape"] = dict(base=S6_BASE, variants=[
    ("edge_mode0", {"edge_mode": 0}),       # attention-weighted messages
    ("edge_mode2", {"edge_mode": 2}),       # message from [h_i, h_j, e_ij]
    ("edge_mode3", {"edge_mode": 3}),       # 2-layer message MLP
    ("no_norm", {"norm_embs": "0_0_0"}),    # no L2-normalised node embeddings
    ("aggr_add", {"aggr": "add"}),
    ("prelu", {"activation": "prelu", "impute_activation": "prelu"}),
    ("concat_states", {"concat_states": True}),
])
# s6 result (control 29.37; s5 keep0.6 28.13 had 8000 epochs at 10/30%): h128 30.59 (10% +3.5, 30% +1.3,
#   50% +1.1) > layers4 29.75 > decoder2 29.51 > control > layers2 27.79 > h32 25.47.
#   e32000 at 10%: 69.66 vs control 67.75 (+1.9 at 10%, E* 29-31k: still improving).
# s7 result (same base, control = s6 size_control 29.37): prelu 30.21 (10% +2.3, 50% +1.3) ~ edge_mode3 30.18
#   (30% +1.1, 50% +1.9, 70% +1.3, 90% +0.4) > concat_states 29.32 ~ control > edge_mode2 28.77
#   > edge_mode0 27.77 > no_norm 27.09 > aggr_add 25.17.

# Stage 8 - combine the stage-6 winner (h128) with the two stage-7 winners, and one more size step.
S8_BASE = {**S6_BASE, "hidden_dim": 128, "edge_dim": 128}
PRELU = {"activation": "prelu", "impute_activation": "prelu"}
STAGES["s8_combo"] = dict(base=S8_BASE, variants=[
    ("h128_control", {}),
    ("h128_prelu", PRELU),
    ("h128_em3", {"edge_mode": 3}),
    ("h128_prelu_em3", {**PRELU, "edge_mode": 3}),
    ("h256", {"hidden_dim": 256, "edge_dim": 256}),
])
# Stage 9 - regularisation / optimisation tricks, run in parallel with stage 8 on its expected winner
# (h128 + prelu + edge_mode3); its control is s8 h128_prelu_em3 (same config, same seeds).
S9_BASE = {**S8_BASE, **PRELU, "edge_mode": 3}
STAGES["s9_reg"] = dict(base=S9_BASE, variants=[
    ("dropout0.1", {"dropout": 0.1}),
    ("adamw_wd0.01", {"optimizer": "adamw", "weight_decay": 0.01}),
    ("ema0.999", {"ema": 0.999}),
    ("masks2", {"n_masks": 2}),
    ("clip1", {"grad_clip": 1.0}),
])
# s8 result: h128_prelu_em3 32.25 > h128_em3 31.62 > h128_prelu 31.19 > h128_control 30.47 (s6 run 30.59)
#   ~ h256 30.34 (90% -1.8). The expected winner held, so stage 9 ran on the right base.
# s9 result (control = s8 h128_prelu_em3 32.25): ema0.999 33.10 (10% +1.4, 50% +2.0, 70% +0.9; the
#   E* endpoint is almost as good as the checkpoint: 33.10 vs 34.13) > adamw_wd0.01 32.49 ~ masks2 32.46
#   ~ clip1 32.41 (all within noise) > dropout0.1 32.17.

# Stage 10 - EMA strength, the small stage-9 gains on top of EMA, and a longer run for 10/30%.
S10_BASE = {**S9_BASE, "ema": 0.999}
STAGES["s10_ema"] = dict(base=S10_BASE, variants=[
    ("ema_control", {}),
    ("ema0.9995", {"ema": 0.9995}),
    ("ema0.9999", {"ema": 0.9999}),
    ("ema_adamw0.01", {"optimizer": "adamw", "weight_decay": 0.01}),
    ("ema_clip1", {"grad_clip": 1.0}),
    ("ema_masks2", {"n_masks": 2}),
    ("ema_lr2e-3", {"learning_rate": 2e-3}),
    ("ema_e32000", {"epochs": 32000, "_rates": [0.1, 0.3]}),
])
# s10 result: ema_lr2e-3 33.84 (50% +1.9, 30% +0.4, 70% +0.3, 10% -0.6) > ema_control 33.45 (s9 run 33.10)
#   > ema_adamw0.01 33.37 > ema0.9995 33.20 > ema_masks2 32.75. 32000 epochs at 10/30% no longer help with
#   EMA (74.95 / 52.31 vs 75.20 / 52.46). ema0.9999 and ema_clip1 stopped on a too-strict re-evaluation
#   check (CUDA float noise); re-run after relaxing it to 1e-5.
LR = {0.1: 1e-3, 0.3: 2e-3, 0.5: 2e-3, 0.7: 2e-3, 0.9: 1e-3}

# Stage 11 - per-rate learning rate (2e-3 at 30-70%), then re-tune the loss weight of the kept cells
# and the edge keep probability, which were chosen for the smaller model without EMA.
S11_BASE = {**S10_BASE, "learning_rate": LR}
STAGES["s11_retune"] = dict(base=S11_BASE, variants=[
    ("lr_control", {}),
    ("lr3e-3", {"learning_rate": 3e-3, "_rates": [0.3, 0.5, 0.7]}),
    ("kw_x2", {"kept_weight": {0.1: 0.3, 0.3: 0.3, 0.5: 0.3, 0.7: 0.1, 0.9: 0.1}}),
    ("kw_x0.5", {"kept_weight": {0.1: 0.075, 0.3: 0.075, 0.5: 0.075, 0.7: 0.025, 0.9: 0.025}}),
    ("keep0.5", {"edge_keep_probability": 0.5}),
    ("keep0.7", {"edge_keep_probability": 0.7}),
])
# s10 re-runs: ema0.9999 33.23, ema_clip1 33.13 (both ~ control).
# s11 result: keep0.5 33.94 > keep0.7 33.62 ~ kw_x2 33.58 ~ lr_control 33.55 > kw_x0.5 33.32; lr3e-3 at
#   30-70% is unstable (one 50% seed diverged: 25.5 +- 5.8). The same per-rate-lr config scored 33.84
#   in s10 and 33.55 here (50%: 31.15 vs 29.73), so all of these are within noise -> the ladder has
#   plateaued. keep0.5 is the only candidate that is consistently ahead at 30-70% (+0.6 to +0.8).

# Stage 12 - confirmation on five fresh seed offsets that no stage has used: the s11 base vs keep 0.5.
# Split in two stages so the four jobs run at once; summarised together (8 seed offsets per variant
# with the s11 run). This also gives an estimate of the final config that is not biased by the
# selection over the ladder's variants.
S12_VARIANTS = [("final_keep0.6", {}), ("final_keep0.5", {"edge_keep_probability": 0.5})]
STAGES["s12a_confirm"] = dict(base=S11_BASE, seeds=[3042, 4042, 5042], variants=S12_VARIANTS)
STAGES["s12b_confirm"] = dict(base=S11_BASE, seeds=[6042, 7042], variants=S12_VARIANTS)
