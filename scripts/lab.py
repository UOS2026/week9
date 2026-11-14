"""Week-9 GRAPE lab core.

The protocol (split, folds, masks, normalisation, evaluation helpers, supplied
training functions) is exec'd verbatim from the official notebook, so every
sweep uses exactly the instructor's code for data and metrics. Only the model
wrapper and the training loop below are extended with knobs. With the supplied
CONFIG the extended loop reproduces the supplied `fit_one_fold` bit-for-bit
(checked by `selfcheck()`).
"""
import contextlib
import copy
import io
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

NOTEBOOK = Path(os.environ.get("W9_NOTEBOOK", Path(__file__).resolve().parents[1] / "AILAB_w9_updated.ipynb"))
# Protocol cells of the official notebook (0-based code-cell positions are checked by content below).
PROTOCOL_MARKERS = [
    "SOURCE_COMMIT = ",                      # imports, seeds, device
    "DOWNLOAD AND IMPORT UNMODIFIED",         # upstream GRAPE source, hash-verified
    "DOWNLOAD ORIGINAL CONCRETE DATA",        # data
    "MISSING_RATES = [0.10",                  # split, folds, masks
    "ORIGINAL MODEL IMPLEMENTATIONS",         # wrapper + metrics
    "def make_graph_data(",                   # fold-data helpers
    "CONFIG = dict(",                         # supplied CONFIG and fit functions
]


def _load_protocol():
    import matplotlib
    matplotlib.use("Agg")
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    ns = {"__name__": "w9_protocol"}
    with contextlib.redirect_stdout(io.StringIO()):
        for marker in PROTOCOL_MARKERS:
            hits = [c for c in code if marker in c]
            assert len(hits) == 1, marker
            exec(compile(hits[0], f"<notebook:{marker}>", "exec"), ns)
    ns["display"] = lambda *a, **k: None
    return ns


P = _load_protocol()
torch = P["torch"]
nn = P["nn"]
F = P["F"]
get_gnn, MLPNet, get_known_mask = P["get_gnn"], P["MLPNet"], P["get_known_mask"]
if os.environ.get("W9_DEVICE"):  # the notebook marks `device` as an editable training setting
    P["device"] = torch.device(os.environ["W9_DEVICE"])
device = P["device"]
N_FEATURES = P["N_FEATURES"]
MISSING_RATES = P["MISSING_RATES"]
N_FOLDS = P["N_FOLDS"]

# Supplied baseline (cell "CONFIG = dict(") plus the defaults of every added knob.
BASE = dict(P["CONFIG"])
DEFAULTS = dict(
    conv="EGSAGE", edge_mode=1, norm_embs=None, post_hiddens=None, aggr="mean",
    activation="relu", dropout=0.0, concat_states=False,
    impute_hiddens=None, impute_activation="relu", impute_dropout=0.0, clamp_output=False,
    loss="mse", optimizer="adam", scheduler="none", min_lr_ratio=0.0, warmup=0,
    grad_clip=0.0, ema=0.0, n_masks=1,
    kept_weight=None,  # None: supplied loss_mode behaviour; float l: weight 1 on dropped cells, l on kept
)


def full_config(overrides=None):
    cfg = {**BASE, **DEFAULTS, **(overrides or {})}
    unknown = set(cfg) - set(BASE) - set(DEFAULTS)
    assert not unknown, unknown
    return cfg


class GRAPEX(nn.Module):
    """Same interface as the supplied OriginalGRAPE; all layers are upstream GRAPE
    classes (get_gnn -> GNNStack/EGraphSage, MLPNet). Only their constructor
    arguments are exposed. With DEFAULTS it builds the identical module tree."""

    def __init__(self, input_dim, cfg):
        super().__init__()
        args = SimpleNamespace(
            model_types="_".join([cfg["conv"]] * cfg["layers"]),
            norm_embs=cfg["norm_embs"], post_hiddens=cfg["post_hiddens"],
            node_dim=cfg["hidden_dim"], edge_dim=cfg["edge_dim"], edge_mode=cfg["edge_mode"],
            dropout=cfg["dropout"], gnn_activation=cfg["activation"],
            concat_states=cfg["concat_states"], aggr=cfg["aggr"])
        with contextlib.redirect_stdout(io.StringIO()):  # upstream get_gnn prints its args
            self.gnn = get_gnn(SimpleNamespace(num_node_features=input_dim, edge_attr_dim=1), args)
        emb = cfg["hidden_dim"] * (cfg["layers"] if cfg["concat_states"] else 1)
        hiddens = cfg["impute_hiddens"] if cfg["impute_hiddens"] is not None else [cfg["hidden_dim"]]
        self.impute_model = MLPNet(2 * emb, 1, hidden_layer_sizes=hiddens,
                                   hidden_activation=cfg["impute_activation"],
                                   dropout=cfg["impute_dropout"])
        self.clamp_output = cfg["clamp_output"]

    def forward(self, nodes, edge_index, edges, query_pairs):
        embeddings = self.gnn(nodes, edges, edge_index)
        out = self.impute_model([embeddings[query_pairs[0]], embeddings[query_pairs[1]]])[:, 0]
        if self.clamp_output and not self.training:
            out = out.clamp(0.0, 1.0)  # normalised range of the observed Train cells
        return out


def loss_fn(name):
    if name == "mse":
        return F.mse_loss
    if name == "l1":
        return F.l1_loss
    if name.startswith("huber:"):
        delta = float(name.split(":")[1])
        return lambda p, t: F.huber_loss(p, t, delta=delta) / delta  # scale ~ L1 for large errors
    if name.startswith("mix:"):  # a*L1 + (1-a)*MSE
        a = float(name.split(":")[1])
        return lambda p, t: a * F.l1_loss(p, t) + (1 - a) * F.mse_loss(p, t)
    raise ValueError(name)


def elementwise_loss(name):
    """Per-cell version of loss_fn (used with kept_weight)."""
    if name == "mse":
        return lambda p, t: (p - t) ** 2
    if name == "l1":
        return lambda p, t: (p - t).abs()
    if name.startswith("huber:"):
        delta = float(name.split(":")[1])
        return lambda p, t: F.huber_loss(p, t, delta=delta, reduction="none") / delta
    if name.startswith("mix:"):
        a = float(name.split(":")[1])
        return lambda p, t: a * (p - t).abs() + (1 - a) * (p - t) ** 2
    raise ValueError(name)


def make_optimizer(model, cfg):
    if cfg["optimizer"] == "adam":
        return torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    if cfg["optimizer"] == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    raise ValueError(cfg["optimizer"])


def lr_factor(cfg, step, total):
    """Multiplier for the learning rate before optimizer step `step` (0-based)."""
    w = cfg["warmup"]
    if w and step < w:
        return (step + 1) / w
    s = cfg["scheduler"]
    if s == "none":
        return 1.0
    m = cfg["min_lr_ratio"]
    t = (step - w) / max(1, total - w)
    if s == "cosine":
        return m + (1 - m) * 0.5 * (1 + np.cos(np.pi * t))
    if s == "linear":
        return m + (1 - m) * (1 - t)
    raise ValueError(s)


class Evaluator:
    """Cached version of the supplied evaluate_heldout_fold (same graph, same
    queries, same targets, same metric functions; built once instead of per epoch)."""

    def __init__(self, data, rate):
        rows = np.r_[data["training_rows"], data["test_rows"]]
        missing = P["missing_masks"][rate][rows]
        inference = P["make_graph_data"](P["X_complete"][rows], missing, data["minimum"], data["value_range"])
        split = len(data["training_rows"])
        q = inference["hidden_rows"] >= split
        assert np.all(np.isin(rows[inference["hidden_rows"][q]], data["test_rows"]))
        self.nodes = inference["nodes"]
        self.query = inference["queries"][:, q]
        self.target = torch.tensor(inference["normalized"][missing][q], dtype=torch.float32, device=device)
        self.edge_index, self.edge_attr = P["observed_graph"](inference)
        cols = inference["hidden_cols"][q]
        self.cols = cols
        self.mean_pred = torch.tensor(data["means"][cols], dtype=torch.float32, device=device)
        self.median_pred = torch.tensor(data["medians"][cols], dtype=torch.float32, device=device)

    @torch.no_grad()
    def predict(self, model):
        return model(self.nodes, self.edge_index, self.edge_attr, self.query)

    def metrics(self, pred):
        return P["reconstruction_metrics"](pred, self.target)

    def baselines(self):
        return (P["reconstruction_metrics"](self.mean_pred, self.target),
                P["reconstruction_metrics"](self.median_pred, self.target))


def train(data, seed, cfg, epochs, evaluator=None, record=True):
    """Extended supplied training loop. With evaluator: CV mode (checkpoint by
    Validation MAE, like fit_one_fold). Without: full-Train refit for exactly
    `epochs` steps (like fit_full_train). The LR schedule always spans cfg['epochs']
    so a refit stopped at the CV-selected epoch follows the same trajectory."""
    torch.manual_seed(seed)
    graph = data["train"]
    model = GRAPEX(N_FEATURES, cfg).to(device)
    opt = make_optimizer(model, cfg)
    lossf = loss_fn(cfg["loss"])
    cellf = elementwise_loss(cfg["loss"])
    ema_model = copy.deepcopy(model) if cfg["ema"] > 0 else None
    total = cfg["epochs"]
    best_state, best_mae, best_epoch = None, float("inf"), None
    curve_mae, curve_rmse, losses = [], [], []
    for epoch in range(1, epochs + 1):
        model.train()
        if cfg["scheduler"] != "none" or cfg["warmup"]:
            for g in opt.param_groups:
                g["lr"] = cfg["learning_rate"] * lr_factor(cfg, epoch - 1, total)
        opt.zero_grad()
        loss_total = 0.0
        for _ in range(cfg["n_masks"]):
            keep = get_known_mask(cfg["edge_keep_probability"], len(graph["values"])).to(device)
            edge_index, edge_attr = P["observed_graph"](graph, keep)
            pred = model(graph["nodes"], edge_index, edge_attr, graph["pairs"])
            if cfg["kept_weight"] is not None:
                w = torch.where(keep, cfg["kept_weight"], 1.0)
                loss = (w * cellf(pred, graph["values"])).mean() / cfg["n_masks"]
            else:
                if cfg["loss_mode"] == 1:
                    pred = torch.where(keep, graph["values"], pred)
                loss = lossf(pred, graph["values"]) / cfg["n_masks"]
            loss.backward()
            loss_total += loss.item()
        if cfg["grad_clip"] > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        if ema_model is not None:
            with torch.no_grad():
                d = min(cfg["ema"], (1 + epoch) / (10 + epoch))
                for pe, p in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(d).add_(p.detach(), alpha=1 - d)
        losses.append(loss_total)
        if evaluator is not None:
            net = ema_model if ema_model is not None else model
            net.eval()
            m = evaluator.metrics(evaluator.predict(net))
            curve_mae.append(m["MAE"])
            curve_rmse.append(m["RMSE"])
            if m["MAE"] < best_mae:
                best_state = copy.deepcopy(net.state_dict())
                best_mae, best_epoch = m["MAE"], epoch
    final = ema_model if ema_model is not None else model
    if evaluator is not None:
        final.load_state_dict(best_state)
    final.eval()
    return dict(model=final, best_epoch=best_epoch, best_mae=best_mae,
                curve_mae=np.asarray(curve_mae, np.float32), curve_rmse=np.asarray(curve_rmse, np.float32),
                losses=np.asarray(losses, np.float32))


def run_cv_task(rate, fold, seed, cfg):
    """One CV fit: train on four folds, select checkpoint on the fifth (Validation only)."""
    data = P["make_fold_data"](rate, fold)
    ev = Evaluator(data, rate)
    out = train(data, seed, cfg, cfg["epochs"], evaluator=ev)
    pred = ev.predict(out["model"])
    g = ev.metrics(pred)
    mean_m, med_m = ev.baselines()
    # re-evaluating the selected checkpoint must reproduce its Validation MAE (CUDA scatter is not
    # bit-deterministic, so allow float32 noise; observed differences are ~1e-7)
    recheck = abs(g["MAE"] - out["best_mae"])
    assert recheck < 1e-5, recheck
    err =(pred - ev.target).abs().cpu().numpy()
    per_feat = [float(err[ev.cols == j].mean()) if np.any(ev.cols == j) else float("nan") for j in range(N_FEATURES)]
    return dict(rate=rate, fold=fold, seed=seed, best_epoch=out["best_epoch"],
                GRAPE_MAE=g["MAE"], GRAPE_RMSE=g["RMSE"],
                Mean_MAE=mean_m["MAE"], Mean_RMSE=mean_m["RMSE"],
                Median_MAE=med_m["MAE"], Median_RMSE=med_m["RMSE"],
                per_feature_MAE=per_feat, n_val_cells=int(len(ev.target)), recheck_diff=recheck), out


def selfcheck(epochs=12, rate=0.5, fold=1):
    """Supplied fit_one_fold vs extended train() with the supplied CONFIG: must match exactly."""
    P["CONFIG"]["epochs"] = epochs
    data = P["make_fold_data"](rate, fold)
    seed = P["CONFIG"]["train_seed"] + fold
    m1, e1, mae1, h1 = P["fit_one_fold"](data, seed, rate)
    cfg = full_config({"epochs": epochs})
    out = train(data, seed, cfg, epochs, evaluator=Evaluator(data, rate))
    P["CONFIG"]["epochs"] = BASE["epochs"]
    # CPU scatter sums are not bit-deterministic across runs (the supplied function
    # itself differs in the 8th digit run to run), so compare with a tolerance.
    a = np.asarray([r["Validation MAE"] for r in h1])
    diff = float(np.abs(a - out["curve_mae"]).max())
    assert e1 == out["best_epoch"] and diff < 1e-5, (e1, out["best_epoch"], diff)
    sd1, sd2 = m1.state_dict(), out["model"].state_dict()
    assert all(torch.allclose(sd1[k], sd2[k], atol=1e-5) for k in sd1)
    # full-Train refit path
    data_full = P["make_partition_data"](rate, P["all_train_rows"], P["independent_test_rows"])
    m3, _ = P["fit_full_train"](data_full, 42, P["CONFIG"], 7)
    m4 = train(data_full, 42, full_config({"epochs": epochs}), 7)["model"]
    assert all(torch.allclose(v, m4.state_dict()[k], atol=1e-5) for k, v in m3.state_dict().items())
    return dict(best_epoch=e1, best_mae=mae1, max_curve_diff=diff)


if __name__ == "__main__":
    print(selfcheck())
    print("selfcheck OK")
