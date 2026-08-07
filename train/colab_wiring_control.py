"""Issue #238 control: how much of the mesh's win at scale is the KNN wiring?

With 120 training samples the KNN-wired mesh reached 0.1555 held-out against the graph-free
per-node MLP's 0.1657, so message-passing does add forecasting skill once there is enough data.
What that run cannot say is how much of the win came from the wiring change, because the
containment control was only ever run at 30 samples:

    30 samples, 25 epochs    containment 0.1731    knn12-3 0.1702
    120 samples, 40 epochs   containment      ?    knn12-3 0.1555

This fills the missing cell.  It trains the plain StretchedForecaster exactly as it exists on
main today (containment wiring: each observation assigned to the one cell that contains it) on
the same 120 samples, same held-out set, same epochs and learning rate as the KNN run.

Two questions get answered:

  1. Does the model currently on main already beat the per-node baseline at this data scale?
     That decides whether the mesh needs the wiring change to be useful at all.
  2. How large is the KNN wiring's contribution at scale?  That decides whether it is worth a
     PR of its own, and with what evidence.

Definitions come from the KNN experiment module; the notebook build inlines that file, so the
import below is stripped when this runs on Colab.

Meant for a Colab GPU.  Run: python train/colab_wiring_control.py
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

# Only the missing arm.  Add the others to re-measure them instead of using PRIOR_120.
ARMS = ["mesh-containment"]

# Measured on 120 training samples, 40 epochs, this same held-out set.
PRIOR_120 = {"persistence": 0.2144, "per-node": 0.1657, "knn12-3": 0.1555}


def split_indices():
    """Held-out window unchanged; training set grown from outside it."""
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


def main():
    """Train the containment control and size the KNN wiring's contribution at scale."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_idx, eval_idx = split_indices()
    n_needed = max(max(train_idx), max(eval_idx)) + 1
    print(f"device={device}. fetching {n_needed} IFS samples (one-time)...")
    dataset = StretchedDataset(
        coarse_res=COARSE_RES, fine_res=FINE_RES, extent_deg=10.0, max_regional_points=200
    )
    samples = [dataset[i] for i in range(n_needed)]
    train_s = [samples[i] for i in train_idx]
    eval_s = [samples[i] for i in eval_idx]
    dim = len(CORE_SURFACE)
    print(f"train {len(train_s)} samples, held-out {len(eval_s)} (unchanged)")

    p_eval = evaluate(None, eval_s, device)
    print(f"\npersistence held-out: {p_eval:.4f}   (prior {PRIOR_120['persistence']:.4f})")
    if abs(p_eval - PRIOR_120["persistence"]) > 5e-4:
        print("WARNING: persistence moved, so the held-out set differs and the stored")
        print("120-sample numbers below are NOT comparable.")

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
            peaks.append(peak)
            if device == "cuda":
                torch.cuda.empty_cache()
        results[name] = (mean_std(bests), mean_std(finals), peaks)

    cont_mean, cont_std = results["mesh-containment"][0]
    pn = PRIOR_120["per-node"]
    knn = PRIOR_120["knn12-3"]

    print(f"\n=== held-out region-weighted MSE, {len(train_s)} train samples, "
          f"{len(SEEDS)} seeds ===")
    print(f"  persistence               {PRIOR_120['persistence']:.4f}")
    print(f"  per-node MLP              {pn:.4f}  (prior)")
    print(f"  mesh, containment (main)  {cont_mean:.4f} +/- {cont_std:.4f}")
    print(f"  mesh, knn12-3             {knn:.4f}  (prior)")

    print(f"\n  containment - per-node = {cont_mean - pn:+.4f}")
    if cont_mean < pn - cont_std:
        print("  => the model already on main beats the per-node baseline at this data scale,")
        print("     so the mesh earns its keep without any wiring change.")
    elif cont_mean > pn + cont_std:
        print("  => the model on main still loses to per-node here: the KNN wiring is not a")
        print("     refinement, it is what makes the mesh work at all.")
    else:
        print("  => the model on main draws level with per-node but does not beat it.")

    wiring = knn - cont_mean
    print(f"\n  knn12-3 - containment = {wiring:+.4f}   (30 samples, 25 epochs: -0.0029)")
    if wiring < -cont_std:
        share = 100.0 * wiring / (knn - pn) if knn != pn else float("nan")
        print(f"  => the KNN wiring accounts for {share:.0f}% of the mesh's margin over")
        print("     per-node, so it is worth proposing on its own evidence.")
    elif wiring > cont_std:
        print("  => containment beats KNN at this scale: the wiring change helped only while")
        print("     data was scarce, and should not be proposed as an improvement.")
    else:
        print("  => the two wirings converge at this data scale: the earlier KNN advantage was")
        print("     faster convergence, not a better ceiling.  Not worth a PR on these numbers.")

    if all(p >= EPOCHS - EVAL_EVERY - 1 for p in results["mesh-containment"][2]):
        print(f"  note: containment had not peaked by epoch {EPOCHS - 1}, so its number is a")
        print("        floor, matching how the other arms were measured.")


if __name__ == "__main__":
    main()
