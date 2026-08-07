"""Issue #238, corrected: does the message passing itself add skill?

The earlier runs compared the stretched mesh against a graph-free per-node MLP and concluded
message passing helps.  That comparison was not sound.  The two arms differed in five ways at
once (graph, per-cell embeddings, encoder, decoder, parameter count), so a win says the bundle
is better, not which part did it.  The mesh carries 423,396 parameters of per-H3-cell embedding
(18.7% of it) while the per-node baseline ignores ``lat_lons`` entirely, and 85.5% of the
region-weighted loss sits on ~5,873 global points whose locations repeat in nearly every sample.
A model that memorises per-location climatology wins that comparison without any message
passing at all.

This isolates the one variable the issue asks about.  Both arms are the same KNN-wired model
with the same weights, the same embeddings, the same encoder and decoder, and the same number of
processor blocks running the same MLPs.  Only the latent graph differs:

    full       the real variable-resolution latent graph, ~35k edges: cells talk to neighbours
    selfloop   each cell connected only to itself: identical parameters and compute path,
               zero information crossing between cells

Because the parameter count is identical, a win for ``full`` cannot be explained by capacity.
``blocks=0`` was rejected as the control precisely because it also deletes ~1M parameters.

Three other corrections to the earlier protocol:

  * the headline number is the FINAL epoch, not the best of ~11 evaluations on the held-out
    set.  Reporting the minimum is early stopping on test: it inflated a fluctuating arm by
    0.0013 and a stable one by 0.0000, moving an attribution from 23% to 10%.  Best is still
    printed, labelled as the optimistic figure it is.
  * five seeds rather than two.  At n=2 the 95% interval on one arm came out wider than the
    entire range of results under discussion.
  * a temporal buffer.  Sample ``idx`` spans timesteps ``idx`` and ``idx+1``, so an adjacent
    split leaks at the boundary, and on a 6-hourly store an eval window sandwiched inside a
    continuous trajectory tests interpolation rather than generalisation.  Training now skips
    8 samples on each side of the held-out window, about two days of gap.

Held-out window stays samples[30:38] so persistence still prints 0.2144.  Regional-only and
global-only errors are reported alongside the weighted loss, since the movable region is the
point of the project but only 14.5% of the metric.

Definitions come from the KNN experiment module; the notebook build inlines that file, so the
import below is stripped when this runs on Colab.

Meant for a Colab GPU.  Run: python train/colab_mp_isolated.py
"""

from collections import OrderedDict

import numpy as np
import torch

from graph_weather.models.layers.stretched_latent_graph import (
    build_variable_resolution_latent_graph,
)
from graph_weather.models.layers.stretched_mesh import build_variable_resolution_mesh
from train.colab_knn_edges import (
    CORE_SURFACE,
    KNNForecaster,
    StretchedDataset,
    evaluate,
    mean_std,
    param_count,
    region_mask,
    sample_loss,
    stretched_config,
)

COARSE_RES, FINE_RES = 2, 3
LR = 1e-3

EVAL_START, N_EVAL = 30, 8
BUFFER = 8
TRAIN_TOTAL = 120
EPOCHS = 40
EVAL_EVERY = 4
SEEDS = [0, 1, 2, 3, 4]

ARMS = ["full", "selfloop"]


class SelfLoopForecaster(KNNForecaster):
    """KNNForecaster whose latent graph is self-loops only, so cells cannot talk.

    Same class, same weights, same processor blocks, same parameter count as the full model.
    Every cell still passes through every block; its only incoming edge is from itself, so the
    aggregated neighbour message carries no information from anywhere else.  A difference
    against the full model is therefore attributable to message passing and not to capacity.
    """

    def _latent_graph(self, mesh, device):
        """Self-loop edges with a zero-distance attribute ([sin 0, cos 0] = [0, 1])."""
        n = len(mesh)
        idx = torch.arange(n, device=device).repeat(2, 1)
        attr = torch.zeros(n, 2, device=device)
        attr[:, 1] = 1.0
        return idx, attr


def _full_latent_graph(model, mesh, device):
    """The real latent graph, as the parent model builds it."""
    g = build_variable_resolution_latent_graph(mesh).to(device)
    return g.edge_index, g.edge_attr


def forward_with_graph(model, features, lat_lons, bbox):
    """Parent forward, but taking the latent graph from the arm rather than hardcoding it."""
    num_obs = features.shape[1]
    device = features.device

    mesh = build_variable_resolution_mesh(bbox, model.config.coarse_res, model.config.fine_res)
    enc_graph, dec_graph = model._knn_graphs(lat_lons, mesh)
    enc_graph, dec_graph = enc_graph.to(device), dec_graph.to(device)

    if isinstance(model, SelfLoopForecaster):
        lat_index, lat_attr = model._latent_graph(mesh, device)
    else:
        lat_index, lat_attr = _full_latent_graph(model, mesh, device)

    mesh_embeds = model._gather_embeddings(mesh, device)
    enc_edge_attr = model.edge_encoder(enc_graph.edge_attr)
    latent_edge_attr = model.latent_edge_encoder(lat_attr)
    dec_edge_attr = model.decoder_edge_encoder(dec_graph.edge_attr)

    outputs = []
    for i in range(features.shape[0]):
        nodes = torch.cat([features[i], mesh_embeds], dim=0)
        nodes = model.node_encoder(nodes)
        nodes, _ = model.encoder_gnn(nodes, enc_graph.edge_index, enc_edge_attr)
        obs_features, cell_features = nodes[:num_obs], nodes[num_obs:]

        cell_features = model.processor(cell_features, lat_index, latent_edge_attr)

        dec_nodes = torch.cat([obs_features, cell_features], dim=0)
        dec_nodes, _ = model.decoder_gnn(dec_nodes, dec_graph.edge_index, dec_edge_attr)
        outputs.append(model.node_decoder(dec_nodes[:num_obs]))

    return torch.stack(outputs, dim=0) + features[..., : model.output_dim]


# Both arms route through the same forward, so the only difference is the latent graph.
KNNForecaster.forward = forward_with_graph


def fetch_samples(dataset, n, cache_fields=27, report_every=10):
    """Fetch samples with progress, reusing global fields across consecutive timesteps.

    ``StretchedDataset.__getitem__`` calls ``_extract_global`` for timesteps ``idx`` and
    ``idx+1``, and each call pulls every variable's whole global field off the store.  Since
    sample ``idx+1`` needs timestep ``idx+1`` again, sequential fetching downloads each
    timestep twice.  Wrapping the field load in a small LRU keyed by (variable, timestep)
    removes the duplication without changing any returned value; the default holds three
    timesteps' worth of fields, which is all the sequential access pattern needs.
    """
    cache = OrderedDict()
    hits = misses = 0

    def field(v, t):
        nonlocal hits, misses
        key = (v, t)
        if key in cache:
            cache.move_to_end(key)
            hits += 1
            return cache[key]
        misses += 1
        cache[key] = dataset.data[v].isel(time=t).values
        if len(cache) > cache_fields:
            cache.popitem(last=False)
        return cache[key]

    def extract_global(t, lat_is, lon_is):
        cols = [(field(v, t)[lat_is, lon_is] - dataset.mean[v]) / dataset.std[v]
                for v in dataset.variables]
        return np.nan_to_num(np.stack(cols, axis=-1).astype(np.float32), nan=0.0)

    dataset._extract_global = extract_global
    samples = []
    for i in range(n):
        samples.append(dataset[i])
        if (i + 1) % report_every == 0 or i == n - 1:
            print(f"  fetched {i + 1}/{n} samples (field loads: {misses}, reused: {hits})",
                  flush=True)
    return samples


def split_indices():
    """Held-out window unchanged, with a temporal buffer excluded from training."""
    eval_idx = list(range(EVAL_START, EVAL_START + N_EVAL))
    before = list(range(EVAL_START - BUFFER))
    after_start = EVAL_START + N_EVAL + BUFFER
    after = list(range(after_start, after_start + (TRAIN_TOTAL - len(before))))
    return before + after, eval_idx


def build(arm, dim):
    """The same KNN-wired model; ``selfloop`` swaps the latent graph for self-loops."""
    cfg = stretched_config(dim)
    if arm == "full":
        return KNNForecaster(cfg, 12, 3)
    if arm == "selfloop":
        return SelfLoopForecaster(cfg, 12, 3)
    raise ValueError(f"unknown arm {arm}")


def split_errors(model, sample, device):
    """Unweighted MSE on regional points and on global points separately."""
    features, lat_lons, target, bbox = sample
    mask = region_mask(lat_lons, bbox, device)
    feats = features.unsqueeze(0).to(device)
    tgt = target.unsqueeze(0).to(device)
    pred = feats[..., : target.shape[-1]] if model is None else model(feats, lat_lons, bbox)
    err = (pred - tgt).pow(2).mean(dim=-1).squeeze(0)
    reg = err[mask].mean().item() if bool(mask.any()) else float("nan")
    glob = err[~mask].mean().item() if bool((~mask).any()) else float("nan")
    return reg, glob


def evaluate_split(model, samples, device):
    """Mean regional-only and global-only MSE over the held-out samples."""
    if model is not None:
        model.eval()
    regs, globs = [], []
    with torch.no_grad():
        for s in samples:
            r, g = split_errors(model, s, device)
            regs.append(r)
            globs.append(g)
    return sum(regs) / len(regs), sum(globs) / len(globs)


def train_tracked(model, train_samples, eval_samples, device, tag):
    """Train for EPOCHS; return the final held-out loss and the (optimistic) best."""
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best, final = float("inf"), float("nan")
    for epoch in range(EPOCHS):
        model.train()
        for s in train_samples:
            opt.zero_grad()
            sample_loss(model, s, device).backward()
            opt.step()
        if epoch % EVAL_EVERY == 0 or epoch == EPOCHS - 1:
            final = evaluate(model, eval_samples, device)
            best = min(best, final)
            print(f"  [{tag}] epoch {epoch:4d}  held-out {final:.4f}")
    return final, best


def main():
    """Isolate message passing: same weights, real latent graph vs self-loops."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_idx, eval_idx = split_indices()
    n_needed = max(max(train_idx), max(eval_idx)) + 1
    print(f"device={device}. fetching {n_needed} IFS samples (one-time)...")
    dataset = StretchedDataset(
        coarse_res=COARSE_RES, fine_res=FINE_RES, extent_deg=10.0, max_regional_points=200
    )
    samples = fetch_samples(dataset, n_needed)
    train_s = [samples[i] for i in train_idx]
    eval_s = [samples[i] for i in eval_idx]
    dim = len(CORE_SURFACE)
    print(f"train {len(train_s)}, held-out {len(eval_s)} = samples"
          f"[{EVAL_START}:{EVAL_START + N_EVAL}], buffer {BUFFER} each side excluded")

    p_eval = evaluate(None, eval_s, device)
    p_reg, p_glob = evaluate_split(None, eval_s, device)
    print(f"\npersistence held-out: {p_eval:.4f}  (must be 0.2144 to stay comparable)")
    if abs(p_eval - 0.2144) > 5e-4:
        print("WARNING: held-out window differs from earlier runs; do not compare across them.")
    print(f"persistence split: regional {p_reg:.4f}, global {p_glob:.4f}")

    results = {}
    for arm in ARMS:
        finals, bests, regs, globs = [], [], [], []
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = build(arm, dim)
            print(f"\ntraining {arm} (seed {seed}, {param_count(model):,} params):")
            final, best = train_tracked(model, train_s, eval_s, device, f"{arm}-s{seed}")
            r, g = evaluate_split(model, eval_s, device)
            finals.append(final)
            bests.append(best)
            regs.append(r)
            globs.append(g)
            if device == "cuda":
                torch.cuda.empty_cache()
        results[arm] = (mean_std(finals), mean_std(bests), mean_std(regs), mean_std(globs))

    print(f"\n=== held-out region-weighted MSE, {len(train_s)} train samples, "
          f"{len(SEEDS)} seeds, FINAL epoch ===")
    print(f"  persistence      {p_eval:.4f}   regional {p_reg:.4f}  global {p_glob:.4f}")
    for arm, ((fm, fs), (bm, _), (rm, _), (gm, _)) in results.items():
        print(f"  {arm:<15} {fm:.4f} +/- {fs:.4f}   regional {rm:.4f}  global {gm:.4f}")
        print(f"  {'':<15} (best-of-N {bm:.4f}, optimistic - not the headline)")

    full, self_ = results["full"][0], results["selfloop"][0]
    diff = full[0] - self_[0]
    tol = max(full[1], self_[1])
    print(f"\n  full latent graph - self-loops = {diff:+.4f}  (seed spread {tol:.4f})")
    print("  both arms have identical parameter counts, so this is message passing alone.")
    if diff < -tol:
        print("  => message passing adds forecasting skill.  #238 answered yes, on a control")
        print("     that differs in exactly one variable.")
    elif diff > tol:
        print("  => cutting the cell-to-cell edges is BETTER.  Message passing is hurting;")
        print("     the mesh's value lies in its embeddings and encoder/decoder.")
    else:
        print("  => no difference beyond seed spread: message passing adds nothing measurable.")
        print("     The earlier mesh-vs-per-node win came from location awareness instead.")

    r_full, r_self = results["full"][2][0], results["selfloop"][2][0]
    print(f"  regional-only: full {r_full:.4f} vs self-loops {r_self:.4f} ({r_full - r_self:+.4f})")
    print("  the movable region is the point of the project but only 14.5% of the metric.")


if __name__ == "__main__":
    main()
