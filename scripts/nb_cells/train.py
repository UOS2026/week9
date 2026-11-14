# Supplied settings (kept for reference; the ladder in §4.3 starts from these).
SUPPLIED_CONFIG = dict(hidden_dim=64, edge_dim=64, layers=3, epochs=150, learning_rate=0.001,
                       weight_decay=0.0, edge_keep_probability=0.7, train_seed=42, loss_mode=0)
# Training-loop knobs added in this lab; these defaults reproduce the supplied loop.
TRAIN_DEFAULTS = dict(loss="mse", kept_weight=None, optimizer="adam", scheduler="none",
                      min_lr_ratio=0.0, warmup=0, grad_clip=0.0, ema=0.0, n_masks=1)

# FINAL SETTINGS PER MISSING RATE — chosen only from Train-internal 5-fold CV (3 seed offsets),
# before any independent Test evaluation. See §4.3 for the step-by-step evidence.
CONFIGS = __FINAL_CONFIGS__
CONFIGS = {rate: {**SUPPLIED_CONFIG, **ARCH_DEFAULTS, **TRAIN_DEFAULTS, **c} for rate, c in CONFIGS.items()}
assert sorted(CONFIGS) == MISSING_RATES
for c in CONFIGS.values():
    assert c["epochs"] >= 1 and 0 < c["edge_keep_probability"] < 1
CONFIG = CONFIGS[MISSING_RATES[0]]  # name kept from the supplied cell
OUTPUT_ROOT = Path("results/grape_cv_refit_test")
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
display(pd.DataFrame(CONFIGS).T.rename_axis("Missing rate")[[
    "epochs", "learning_rate", "edge_keep_probability", "loss", "loss_mode", "kept_weight",
    "hidden_dim", "edge_dim", "layers", "edge_mode", "aggr", "activation", "dropout",
    "weight_decay", "ema", "clamp_output"]])

def cell_loss(name):
    """Per-cell reconstruction loss (freely changed in this lab)."""
    if name == "mse":
        return lambda p, t: (p - t) ** 2
    if name == "l1":
        return lambda p, t: (p - t).abs()
    if name.startswith("huber:"):
        delta = float(name.split(":")[1])
        return lambda p, t: F.huber_loss(p, t, delta=delta, reduction="none") / delta
    raise ValueError(name)

def training_loss(predictions, targets, keep, config):
    """kept_weight=None: supplied behaviour (loss_mode 0 = all observed cells, loss_mode 1 = only
    the cells whose edges were dropped this step, as in the original GRAPE). kept_weight=w:
    weight 1 on dropped cells and w on the cells still visible as edges."""
    err = cell_loss(config["loss"])(predictions, targets)
    if config["kept_weight"] is not None:
        return (torch.where(keep, config["kept_weight"], 1.0) * err).mean()
    if config["loss_mode"] == 1:
        err = torch.where(keep, torch.zeros_like(err), err)
    return err.mean()

def lr_factor(config, step):
    w, total = config["warmup"], config["epochs"]
    if w and step < w:
        return (step + 1) / w
    t = (step - w) / max(1, total - w)
    m = config["min_lr_ratio"]
    return {"none": 1.0, "cosine": m + (1 - m) * 0.5 * (1 + np.cos(np.pi * t)),
            "linear": m + (1 - m) * (1 - t)}[config["scheduler"]]

class HeldoutEvaluator:
    """Same graph, queries, targets and metric as evaluate_heldout_fold below, built once per fold
    instead of once per epoch (only speeds up per-epoch checkpoint selection)."""
    def __init__(self, data, rate):
        rows = np.r_[data["training_rows"], data["test_rows"]]
        missing = missing_masks[rate][rows]
        inference = make_graph_data(X_complete[rows], missing, data["minimum"], data["value_range"])
        query_is_test = inference["hidden_rows"] >= len(data["training_rows"])
        assert np.all(np.isin(rows[inference["hidden_rows"][query_is_test]], data["test_rows"]))
        self.nodes, self.query = inference["nodes"], inference["queries"][:, query_is_test]
        self.target = torch.tensor(inference["normalized"][missing][query_is_test],
                                   dtype=torch.float32, device=device)
        self.edge_index, self.edge_attr = observed_graph(inference)

    @torch.no_grad()
    def __call__(self, model):
        pred = model(self.nodes, self.edge_index, self.edge_attr, self.query)
        return reconstruction_metrics(pred, self.target)

def train_grape(data, seed, config, epochs, evaluator=None):
    """Supplied loop + loss/kept-weight, LR schedule, gradient clipping, EMA and multi-mask
    options. With an evaluator it keeps the checkpoint with the lowest Validation MAE
    (supplied selector); without one it trains exactly `epochs` steps (full-Train refit).
    The LR schedule always spans config["epochs"], so a refit stopped at the CV-selected
    epoch follows the same trajectory as the CV fits."""
    torch.manual_seed(seed)
    graph = data["train"]
    model = OriginalGRAPE(N_FEATURES, config).to(device)
    optimizer_class = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[config["optimizer"]]
    optimizer = optimizer_class(model.parameters(), lr=config["learning_rate"],
                                weight_decay=config["weight_decay"])
    ema_model = copy.deepcopy(model) if config["ema"] > 0 else None
    best_state, best_mae, best_epoch = None, float("inf"), None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        if config["scheduler"] != "none" or config["warmup"]:
            for group in optimizer.param_groups:
                group["lr"] = config["learning_rate"] * lr_factor(config, epoch - 1)
        optimizer.zero_grad()
        total_loss = 0.0
        for _ in range(config["n_masks"]):
            keep = get_known_mask(config["edge_keep_probability"], len(graph["values"])).to(device)
            edge_index, edge_attr = observed_graph(graph, keep)
            pred = model(graph["nodes"], edge_index, edge_attr, graph["pairs"])
            loss = training_loss(pred, graph["values"], keep, config) / config["n_masks"]
            loss.backward()
            total_loss += loss.item()
        if config["grad_clip"] > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
        optimizer.step()
        if ema_model is not None:
            with torch.no_grad():
                decay = min(config["ema"], (1 + epoch) / (10 + epoch))
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(decay).add_(p.detach(), alpha=1 - decay)
        row = {"Epoch": epoch, "Train loss": total_loss}
        if evaluator is not None:
            net = (ema_model if ema_model is not None else model).eval()
            metrics = evaluator(net)
            row["Validation MAE"] = metrics["MAE"]
            if metrics["MAE"] < best_mae:
                best_state = copy.deepcopy(net.state_dict())
                best_mae, best_epoch = metrics["MAE"], epoch
        history.append(row)
    final = ema_model if ema_model is not None else model
    if evaluator is not None:
        assert best_state is not None
        final.load_state_dict(best_state)
    return final.eval(), best_epoch, best_mae, history

def fit_one_fold(data, seed, rate):
    config = CONFIGS[rate]
    return train_grape(data, seed, config, config["epochs"], HeldoutEvaluator(data, rate))

def evaluate_heldout_fold(model, data, rate):
    # Inference only: observed held-out values may provide graph context.
    rows = np.r_[data["training_rows"], data["test_rows"]]
    missing = missing_masks[rate][rows]
    inference = make_graph_data(X_complete[rows], missing, data["minimum"], data["value_range"])
    split = len(data["training_rows"])
    query_is_test = inference["hidden_rows"] >= split
    assert np.all(np.isin(rows[inference["hidden_rows"][query_is_test]], data["test_rows"]))
    query = inference["queries"][:, query_is_test]
    target = torch.tensor(inference["normalized"][missing][query_is_test], dtype=torch.float32, device=device)
    edge_index, edge_attr = observed_graph(inference)
    with torch.no_grad():
        pred = model(inference["nodes"], edge_index, edge_attr, query)
    mean_pred = torch.tensor(data["means"][inference["hidden_cols"][query_is_test]],
                             dtype=torch.float32, device=device)
    median_pred = torch.tensor(data["medians"][inference["hidden_cols"][query_is_test]],
                               dtype=torch.float32, device=device)
    return (reconstruction_metrics(pred, target), reconstruction_metrics(mean_pred, target),
            reconstruction_metrics(median_pred, target), pred, target)

def fit_full_train(data, seed, config, epochs):
    model, _, _, history = train_grape(data, seed, config, epochs)
    return model, history
