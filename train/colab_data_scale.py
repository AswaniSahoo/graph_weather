"""Issue #238, final variable: is the mesh's remaining gap a data ceiling?

Three constraints have been tested so far, and removing each one shrank the gap between the
stretched mesh and a graph-free per-node MLP on held-out movable IFS regions:

    containment wiring, 25 epochs   mesh 0.1731   gap +0.0071
    grid_disk ring,     25 epochs   mesh 0.1715   gap +0.0055
    KNN wiring,         25 epochs   mesh 0.1702   gap +0.0042
    KNN wiring,        150 epochs   mesh 0.1665   gap +0.0015   (per-node 0.1650)

At 150 epochs the mesh peaked around epoch 50-110 and then degraded to 0.1830, while the
per-node model improved monotonically and never overfitted.  2.27M parameters against 30
training samples is roughly 75,000 parameters per example, so the mesh runs out of data long
before it runs out of capability.  Data is the one constraint left untested.

This trains on 4x the data with the held-out set unchanged, so persistence stays 0.2144 and
every earlier number remains comparable.  The extra samples are drawn from beyond the held-out
window rather than around it:

    eval   samples[30:38]                        (identical to every previous run)
    train  samples[0:30] + samples[38:128]       (120 samples, was 30)

Each epoch now covers 4x the steps, so 40 epochs here is about the same optimiser-step budget
as the 150-epoch run.  What matters is not only who wins but how much each arm gains from the
extra data: an arm that is data-limited should improve substantially, one that has saturated
should barely move.

Definitions come from the KNN experiment module; the notebook build inlines that file, so the
import below is stripped when this runs on Colab.

Meant for a Colab GPU.  Run: python train/colab_data_scale.py
"""

import torch

from train.colab_knn_edges import (
    CORE_SURFACE,
    KNNForecaster,
    PerNodeBaseline,
    StretchedDataset,
    evaluate,
    mean_std,
    param_count,
    sample_loss,
    stretched_config,
)

COARSE_RES, FINE_RES = 2, 3
LR = 1e-3

EVAL_START, N_EVAL = 30, 8
BASE_TRAIN = 30
EXTRA_TRAIN = 90
EPOCHS = 40
EVAL_EVERY = 4
SEEDS = [0, 1]
ARMS = ["per-node", "knn12-3"]

# Best held-out from the 150-epoch run on 30 training samples, same held-out set.
PRIOR_30 = {"persistence": 0.2144, "per-node": 0.1650, "knn12-3": 0.1665}


def split_indices():
    """Held-out window unchanged; training set grown from outside it.

    Returns (train_idx, eval_idx).  Keeping eval at samples[30:38] is what lets this run be
    compared against every earlier one - persistence must still come out at 0.2144.
    """
    eval_idx = list(range(EVAL_START, EVAL_START + N_EVAL))
    after = EVAL_START + N_EVAL
    train_idx = list(range(BASE_TRAIN)) + list(range(after, after + EXTRA_TRAIN))
    return train_idx, eval_idx


def build(name, dim):
    """Construct one arm by name."""
    if name == "per-node":
        return PerNodeBaseline(dim)
    if name == "knn12-3":
        return KNNForecaster(stretched_config(dim), 12, 3)
    if name == "mesh-containment":
        return stretched_config(dim).build()
    raise ValueError(f"unknown arm {name}")


def train_tracked(model, train_samples, eval_samples, device, tag):
    """Train for EPOCHS, sampling held-out every EVAL_EVERY, returning best/final/peak."""
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best, best_epoch = float("inf"), -1
    final = float("nan")
    for epoch in range(EPOCHS):
        model.train()
        for s in train_samples:
            opt.zero_grad()
            sample_loss(model, s, device).backward()
            opt.step()
        if epoch % EVAL_EVERY == 0 or epoch == EPOCHS - 1:
            final = evaluate(model, eval_samples, device)
            if final < best:
                best, best_epoch = final, epoch
            flag = "  <- best" if best_epoch == epoch else ""
            print(f"  [{tag}] epoch {epoch:4d}  held-out {final:.4f}{flag}")
    return best, final, best_epoch


def overfit_note(best_epoch, final, best):
    """Describe whether an arm was still improving, or peaked and then degraded."""
    late = best_epoch >= EPOCHS - EVAL_EVERY - 1
    if late:
        return "still improving at the end (not yet data-limited)"
    return f"peaked at epoch {best_epoch} then degraded to {final:.4f} (data-limited)"


def main():
    """Train the decisive arms on 4x data and report how much each gains."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_idx, eval_idx = split_indices()
    n_needed = max(max(train_idx), max(eval_idx)) + 1
    print(f"device={device}. fetching {n_needed} IFS samples (one-time, slower than before)...")
    dataset = StretchedDataset(
        coarse_res=COARSE_RES, fine_res=FINE_RES, extent_deg=10.0, max_regional_points=200
    )
    samples = [dataset[i] for i in range(n_needed)]
    train_s = [samples[i] for i in train_idx]
    eval_s = [samples[i] for i in eval_idx]
    dim = len(CORE_SURFACE)
    print(f"train {len(train_s)} samples (was {BASE_TRAIN}), held-out {len(eval_s)} unchanged")

    p_eval = evaluate(None, eval_s, device)
    print(f"\npersistence held-out: {p_eval:.4f}   (prior {PRIOR_30['persistence']:.4f})")
    if abs(p_eval - PRIOR_30["persistence"]) > 5e-4:
        print("WARNING: persistence moved, so the held-out set is not the one used before and")
        print("the 30-sample reference numbers below are NOT comparable.")
    print(f"reference on {BASE_TRAIN} samples: per-node {PRIOR_30['per-node']:.4f}, "
          f"knn12-3 {PRIOR_30['knn12-3']:.4f}")

    results = {}
    for name in ARMS:
        bests, finals, peaks = [], [], []
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = build(name, dim)
            print(f"\ntraining {name} (seed {seed}, {param_count(model):,} params, "
                  f"{EPOCHS} epochs x {len(train_s)} samples):")
            best, final, peak = train_tracked(model, train_s, eval_s, device, f"{name}-s{seed}")
            bests.append(best)
            finals.append(final)
            peaks.append((peak, final, best))
            if device == "cuda":
                torch.cuda.empty_cache()
        results[name] = (mean_std(bests), mean_std(finals), peaks)

    print(f"\n=== held-out region-weighted MSE, {len(train_s)} train samples, "
          f"{len(SEEDS)} seeds ===")
    print(f"  persistence        {p_eval:.4f}")
    for name, ((bm, bs), (fm, fs), peaks) in results.items():
        gained = PRIOR_30[name] - bm
        print(f"  {name:<12} best {bm:.4f} +/- {bs:.4f}   final {fm:.4f} +/- {fs:.4f}")
        print(f"  {'':<12} gain from 4x data: {gained:+.4f} "
              f"(was {PRIOR_30[name]:.4f} on {BASE_TRAIN} samples)")
        for peak, final, best in peaks:
            print(f"  {'':<12} {overfit_note(peak, final, best)}")

    pn_mean, pn_std = results["per-node"][0]
    mesh_mean, mesh_std = results["knn12-3"][0]
    gap = mesh_mean - pn_mean
    tol = max(pn_std, mesh_std)
    pn_gain = PRIOR_30["per-node"] - pn_mean
    mesh_gain = PRIOR_30["knn12-3"] - mesh_mean

    print(f"\n  mesh - per-node = {gap:+.4f}   (30 samples: +0.0015, 25 epochs: +0.0042)")
    if gap < -tol:
        print("  => the mesh beats the per-node model once given enough data:")
        print("     message-passing does add forecasting skill.  #238 answered yes.")
    elif mesh_gain > pn_gain + tol:
        print("  => the mesh still trails, but it gained more from the extra data than the")
        print(f"     per-node model did ({mesh_gain:+.4f} vs {pn_gain:+.4f}), so it remains")
        print("     data-limited rather than architecturally beaten.  More data should help.")
    else:
        print("  => the mesh trails and gains no more from data than the per-node model does.")
        print("     With wiring, training time and data all ruled out, the gap is architectural.")

    still_climbing = [
        n for n, (_, _, peaks) in results.items()
        if all(p >= EPOCHS - EVAL_EVERY - 1 for p, _, _ in peaks)
    ]
    if still_climbing:
        print(f"  note: {', '.join(still_climbing)} had not peaked by epoch {EPOCHS - 1}, so")
        print("        these numbers are a floor, not a converged result.")


if __name__ == "__main__":
    main()
