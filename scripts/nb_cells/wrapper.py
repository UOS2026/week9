# ORIGINAL MODEL IMPLEMENTATIONS — downloaded unchanged and verified above.
from models.gnn_model import get_gnn
from models.prediction_model import MLPNet
from utils.utils import get_known_mask
from types import SimpleNamespace
import contextlib
import io

# Lab #9 change: the constructor arguments of the upstream classes are read from the config
# instead of being fixed. No layer is defined here; every GNN/decoder layer is still upstream
# GRAPE (get_gnn -> GNNStack/EGraphSage, MLPNet). These defaults rebuild the supplied wrapper.
ARCH_DEFAULTS = dict(edge_mode=1, norm_embs=None, post_hiddens=None, aggr="mean",
                     activation="relu", dropout=0.0, concat_states=False,
                     impute_hiddens=None, impute_activation="relu", impute_dropout=0.0,
                     clamp_output=False)

class OriginalGRAPE(nn.Module):
    """Interface wrapper only: all GNN and decoder layers come from upstream GRAPE."""
    def __init__(self, input_dim, config):
        super().__init__()
        c = {**ARCH_DEFAULTS, **config}
        args = SimpleNamespace(
            model_types="_".join(["EGSAGE"] * c["layers"]),
            norm_embs=c["norm_embs"], post_hiddens=c["post_hiddens"], node_dim=c["hidden_dim"],
            edge_dim=c["edge_dim"], edge_mode=c["edge_mode"], dropout=c["dropout"],
            gnn_activation=c["activation"], concat_states=c["concat_states"], aggr=c["aggr"])
        with contextlib.redirect_stdout(io.StringIO()):  # upstream get_gnn prints its arguments
            self.gnn = get_gnn(SimpleNamespace(num_node_features=input_dim, edge_attr_dim=1), args)
        embedding_dim = c["hidden_dim"] * (c["layers"] if c["concat_states"] else 1)
        hiddens = c["impute_hiddens"] if c["impute_hiddens"] is not None else [c["hidden_dim"]]
        self.impute_model = MLPNet(2 * embedding_dim, 1, hidden_layer_sizes=hiddens,
            hidden_activation=c["impute_activation"], dropout=c["impute_dropout"])
        self.clamp_output = c["clamp_output"]

    def forward(self, nodes, edge_index, edges, query_pairs):
        embeddings = self.gnn(nodes, edges, edge_index)
        out = self.impute_model([
            embeddings[query_pairs[0]], embeddings[query_pairs[1]]])[:, 0]
        if self.clamp_output and not self.training:
            out = out.clamp(0.0, 1.0)  # normalised range of the observed Train cells
        return out

def reconstruction_metrics(predictions, targets):
    assert predictions.shape == targets.shape and torch.isfinite(predictions).all()
    return {"RMSE": float(torch.sqrt(F.mse_loss(predictions, targets)).item()),
            "MAE": float(F.l1_loss(predictions, targets).item())}
