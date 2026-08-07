"""Issue #238 follow-up: do distance-based KNN edges make the mesh pay off?

The previous ablation found a graph-free per-node MLP (0.1660) beating the stretched mesh
(0.1731), and that wiring each observation to its grid_disk(cell, 1) ring barely helped
(0.1715).  Reading anemoi-core (the stretched-grid library behind the Bris model in #240)
showed two differences that explain why:

1. Their mesh is coarser than their data (roughly 8 data points per mesh node regionally),
   so the mesh actually aggregates.  Ours emits one global observation per coarse cell, at
   the cell centre, so there are 1.03 observations per mesh cell and nothing to aggregate.
2. They connect observations and mesh by k-nearest-neighbour distance, not containment:
   each mesh node gathers its 12 nearest data points, each data point reads its 3 nearest
   mesh nodes.  Our containment wiring gives every observation inside a cell the *same*
   mesh context - 16 obs in one cell share one context set - so the decoder cannot tell
   them apart.  The grid_disk ring did not fix that, because the ring is a property of the
   cell, not of the observation.

This tests the wiring half.  KNNForecaster keeps the model identical and changes only which
nodes talk to which, plus edge features that carry direction as well as distance (anemoi
attaches both EdgeLength and EdgeDirection; ours carried distance only, so an observation
north of a cell centre looked identical to one the same distance south).

Arms are compared against the stored priors from the completed runs, which is valid as long
as persistence still prints 0.2144 (the dataset is reproducible via seed + idx).

Meant for a Colab GPU.  Run: python train/colab_knn_edges.py
"""

import h3
import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree
from torch_geometric.data import Data

from graph_weather.data.regional_dataset import CORE_SURFACE
from graph_weather.data.stretched_dataset import StretchedDataset
from graph_weather.models.layers.graph_net_block import MLP
from graph_weather.models.layers.stretched_latent_graph import (
    build_variable_resolution_latent_graph,
)
from graph_weather.models.layers.stretched_mesh import (
    assign_points_to_mesh,
    build_variable_resolution_mesh,
)
from graph_weather.models.losses import regional_weighted_mse
from graph_weather.models.stretched_forecast import (
    StretchedForecaster,
    StretchedForecasterConfig,
)

COARSE_RES, FINE_RES = 2, 3
REGION_WEIGHT = 5.0
N_TRAIN, N_EVAL = 30, 8
EPOCHS = 25
LR = 1e-3
SEEDS = [0, 1, 2]

# (label, k_encoder, k_decoder) per KNN arm.  k_encoder is how many observations each mesh
# cell gathers; k_decoder is how many cells each observation reads back from.
KNN_ARMS = [("knn3-3", 3, 3), ("knn12-3", 12, 3)]

# Held-out region-weighted MSE from the completed runs, reused so we only train what is new.
PRIOR = {"persistence": 0.2144, "per-node": 0.1660, "mesh": 0.1731, "griddisk": 0.1715}


def _to_cartesian(coords):
    """Unit-sphere xyz for (lat, lon) in degrees.

    Euclidean (chord) order matches great-circle order, so a KD-tree over these points
    returns the same neighbours as a great-circle search.
    """
    arr = np.asarray(coords, dtype=np.float64)
    lat, lon = np.radians(arr[:, 0]), np.radians(arr[:, 1])
    return np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1
    )


def _bearing(src, dst):
    """Initial great-circle bearing from each src to each dst, both (lat, lon) degrees.

    This is the direction feature our edges were missing: without it an observation north
    of a cell centre is indistinguishable from one the same distance south.
    """
    lat1, lon1 = np.radians(src[:, 0]), np.radians(src[:, 1])
    lat2, lon2 = np.radians(dst[:, 0]), np.radians(dst[:, 1])
    dlon = lon2 - lon1
    y = np.sin(dlon) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return np.arctan2(y, x)


def _edge_attrs(from_ll, to_ll, chord):
    """Edge features [sin d, cos d, sin bearing, cos bearing] for great-circle distance d."""
    dist = 2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))
    bear = _bearing(from_ll, to_ll)
    return np.stack([np.sin(dist), np.cos(dist), np.sin(bear), np.cos(bear)], axis=-1)


class KNNForecaster(StretchedForecaster):
    """StretchedForecaster wired by k-nearest distance instead of cell containment.

    Mirrors anemoi-core's stretched-grid config: each mesh cell gathers its ``k_enc``
    nearest observations, each observation reads back from its ``k_dec`` nearest cells.
    Because neighbours are chosen per observation rather than per cell, two observations in
    the same cell no longer receive identical mesh context.  Edge features carry direction
    as well as distance, so the edge encoders take 4 inputs rather than 2.
    """

    def __init__(self, config, k_enc=12, k_dec=3):
        """Build the parent model, then widen the edge encoders for directional features."""
        super().__init__(config)
        self.k_enc = k_enc
        self.k_dec = k_dec
        self.edge_encoder = MLP(
            4,
            config.edge_dim,
            config.hidden_dim_processor_edge,
            config.hidden_layers_processor_edge,
            config.norm_type,
            config.use_checkpointing,
        )
        self.decoder_edge_encoder = MLP(
            4,
            config.edge_dim,
            config.hidden_dim_processor_edge,
            config.hidden_layers_processor_edge,
            config.norm_type,
            config.use_checkpointing,
        )

    def _knn_graphs(self, lat_lons, mesh):
        """Build the encoder (obs -> cell) and decoder (cell -> obs) KNN graphs.

        The two use different queries on purpose: the encoder is cell-centric so each cell
        aggregates a neighbourhood of observations, the decoder is observation-centric so
        each observation reads a small local set of cells.
        """
        num_obs = len(lat_lons)
        cell_ll = np.array([h3.cell_to_latlng(c) for c in mesh], dtype=np.float64)
        obs_ll = np.asarray(lat_lons, dtype=np.float64)
        obs_xyz, cell_xyz = _to_cartesian(obs_ll), _to_cartesian(cell_ll)

        # Encoder: for every cell, its k_enc nearest observations.  Edges point obs -> cell.
        k_enc = min(self.k_enc, num_obs)
        dist_c, idx_c = cKDTree(obs_xyz).query(cell_xyz, k=k_enc)
        dist_c, idx_c = np.atleast_2d(dist_c), np.atleast_2d(idx_c)
        cell_rows = np.repeat(np.arange(len(mesh)), k_enc)
        obs_cols = idx_c.reshape(-1)
        enc_index = torch.tensor(
            np.stack([obs_cols, num_obs + cell_rows]), dtype=torch.long
        )
        enc_attr = torch.tensor(
            _edge_attrs(obs_ll[obs_cols], cell_ll[cell_rows], dist_c.reshape(-1)),
            dtype=torch.float,
        )

        # Decoder: for every observation, its k_dec nearest cells.  Edges point cell -> obs.
        k_dec = min(self.k_dec, len(mesh))
        dist_o, idx_o = cKDTree(cell_xyz).query(obs_xyz, k=k_dec)
        dist_o, idx_o = np.atleast_2d(dist_o), np.atleast_2d(idx_o)
        obs_rows = np.repeat(np.arange(num_obs), k_dec)
        cell_cols = idx_o.reshape(-1)
        dec_index = torch.tensor(
            np.stack([num_obs + cell_cols, obs_rows]), dtype=torch.long
        )
        dec_attr = torch.tensor(
            _edge_attrs(obs_ll[obs_rows], cell_ll[cell_cols], dist_o.reshape(-1)),
            dtype=torch.float,
        )
        return Data(edge_index=enc_index, edge_attr=enc_attr), Data(
            edge_index=dec_index, edge_attr=dec_attr
        )

    def forward(self, features, lat_lons, bbox):
        """Parent forward, but with independent KNN encoder and decoder graphs."""
        num_obs = features.shape[1]
        device = features.device

        mesh = build_variable_resolution_mesh(bbox, self.config.coarse_res, self.config.fine_res)
        enc_graph, dec_graph = self._knn_graphs(lat_lons, mesh)
        enc_graph, dec_graph = enc_graph.to(device), dec_graph.to(device)
        lat_graph = build_variable_resolution_latent_graph(mesh).to(device)
        mesh_embeds = self._gather_embeddings(mesh, device)

        enc_edge_attr = self.edge_encoder(enc_graph.edge_attr)
        latent_edge_attr = self.latent_edge_encoder(lat_graph.edge_attr)
        dec_edge_attr = self.decoder_edge_encoder(dec_graph.edge_attr)

        outputs = []
        for i in range(features.shape[0]):
            nodes = torch.cat([features[i], mesh_embeds], dim=0)
            nodes = self.node_encoder(nodes)
            nodes, _ = self.encoder_gnn(nodes, enc_graph.edge_index, enc_edge_attr)
            obs_features, cell_features = nodes[:num_obs], nodes[num_obs:]

            cell_features = self.processor(cell_features, lat_graph.edge_index, latent_edge_attr)

            dec_nodes = torch.cat([obs_features, cell_features], dim=0)
            dec_nodes, _ = self.decoder_gnn(dec_nodes, dec_graph.edge_index, dec_edge_attr)
            outputs.append(self.node_decoder(dec_nodes[:num_obs]))

        return torch.stack(outputs, dim=0) + features[..., : self.output_dim]


class PerNodeBaseline(nn.Module):
    """Predict each observation's next state from its own features alone, no graph."""

    def __init__(self, dim, hidden=128):
        """Build a per-node residual MLP: features -> hidden -> hidden -> features delta."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, features, lat_lons, bbox):
        """Return features + a per-node learned delta; lat_lons and bbox are ignored."""
        return features + self.net(features)


def region_mask(lat_lons, bbox, device):
    """Fine-cell (regional) mask matching the model's own point assignment."""
    mesh = build_variable_resolution_mesh(bbox, COARSE_RES, FINE_RES)
    assigned = assign_points_to_mesh(lat_lons, mesh, COARSE_RES, FINE_RES)
    return torch.tensor([h3.get_resolution(c) == FINE_RES for c in assigned], device=device)


def sample_loss(model, sample, device):
    """Region-weighted MSE of model (or persistence when model is None) on one sample."""
    features, lat_lons, target, bbox = sample
    mask = region_mask(lat_lons, bbox, device)
    feats = features.unsqueeze(0).to(device)
    tgt = target.unsqueeze(0).to(device)
    pred = feats[..., : target.shape[-1]] if model is None else model(feats, lat_lons, bbox)
    return regional_weighted_mse(pred, tgt, mask, REGION_WEIGHT)


def evaluate(model, samples, device):
    """Mean held-out region-weighted loss with no grad."""
    if model is not None:
        model.eval()
    total = 0.0
    with torch.no_grad():
        for s in samples:
            total += sample_loss(model, s, device).item()
    return total / len(samples)


def train(model, train_samples, eval_samples, device, tag):
    """Train over train_samples for EPOCHS; print held-out loss periodically."""
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    for epoch in range(EPOCHS):
        model.train()
        for s in train_samples:
            opt.zero_grad()
            sample_loss(model, s, device).backward()
            opt.step()
        if epoch % 5 == 0 or epoch == EPOCHS - 1:
            ev = evaluate(model, eval_samples, device)
            print(f"  [{tag}] epoch {epoch:3d}  held-out {ev:.4f}")
    return evaluate(model, eval_samples, device)


def param_count(model):
    """Total trainable parameters, for the capacity caveat."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def mean_std(values):
    """Mean and population std of a small list, without numpy."""
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return mean, var**0.5


def stretched_config(dim):
    """The shared config for every mesh arm (fixed StretchedForecaster, post-#237)."""
    return StretchedForecasterConfig(
        feature_dim=dim,
        aux_dim=0,
        coarse_res=COARSE_RES,
        fine_res=FINE_RES,
        node_dim=64,
        edge_dim=64,
        num_blocks=4,
    )


def run_arm(build_fn, train_s, eval_s, device, name):
    """Train one model family across SEEDS; return the list of held-out losses."""
    results = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = build_fn()
        print(f"\ntraining {name} (seed {seed}, {param_count(model):,} params):")
        results.append(train(model, train_s, eval_s, device, f"{name}-s{seed}"))
        if device == "cuda":
            torch.cuda.empty_cache()
    return results


def main():
    """Train the KNN-wired arms and compare them against the stored priors."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}. fetching {N_TRAIN}+{N_EVAL} IFS samples (one-time)...")
    dataset = StretchedDataset(
        coarse_res=COARSE_RES, fine_res=FINE_RES, extent_deg=10.0, max_regional_points=200
    )
    samples = [dataset[i] for i in range(N_TRAIN + N_EVAL)]
    train_s, eval_s = samples[:N_TRAIN], samples[N_TRAIN:]
    dim = len(CORE_SURFACE)

    p_eval = evaluate(None, eval_s, device)
    print(f"\npersistence held-out: {p_eval:.4f}   (prior {PRIOR['persistence']:.4f})")
    if abs(p_eval - PRIOR["persistence"]) > 5e-4:
        print("WARNING: persistence differs from the prior run - the stored numbers below")
        print("are not comparable and every arm needs retraining.")

    results = {}
    for label, k_enc, k_dec in KNN_ARMS:
        results[label] = mean_std(
            run_arm(
                lambda ke=k_enc, kd=k_dec: KNNForecaster(stretched_config(dim), ke, kd),
                train_s,
                eval_s,
                device,
                label,
            )
        )

    print(f"\n=== held-out region-weighted MSE over {len(SEEDS)} seeds ===")
    print(f"  persistence                    {PRIOR['persistence']:.4f}  (prior)")
    print(f"  per-node MLP                   {PRIOR['per-node']:.4f}  (prior)")
    print(f"  mesh, containment 1 cell       {PRIOR['mesh']:.4f}  (prior)")
    print(f"  mesh, grid_disk ring           {PRIOR['griddisk']:.4f}  (prior)")
    for label, (mean, std) in results.items():
        print(f"  mesh, {label:<24} {mean:.4f} +/- {std:.4f}")

    best_label, (best_mean, best_std) = min(results.items(), key=lambda kv: kv[1][0])
    gap = best_mean - PRIOR["per-node"]
    print(f"\n  best KNN arm ({best_label}) - per-node = {gap:+.4f}  (negative => the mesh wins)")
    if gap < -best_std:
        print("  => KNN wiring beats the per-node baseline: message-passing pays off.")
    elif gap > best_std:
        print("  => still loses to per-node: wiring is not the blocker, check data/mesh ratio.")
    else:
        print("  => tie within seed spread: KNN closes the gap but does not clearly win.")
    vs_mesh = best_mean - PRIOR["mesh"]
    print(f"  best KNN arm - containment mesh = {vs_mesh:+.4f}  (negative: wiring helps)")


if __name__ == "__main__":
    main()
