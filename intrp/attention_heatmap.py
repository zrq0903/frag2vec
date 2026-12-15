#!/usr/bin/env python3
"""Plot Integrated Gradients for single-base predictions near the left cut."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "utils"))

from linear_probes import load_encoder, make_dataset
from models import CUT, MASK, T, restore_masked_bases
from preprocess import collate_fragments
from train_base import load_metadata_paths


SHARED_DATA = Path("/dcai/projects/iu_0082/shared_data")
MODEL_DIR = PROJECT / "output/fragment_mlm_2"
TARGETS = (1, 2, 3)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--checkpoint", type=Path, default=MODEL_DIR / "best.pt")
    parser.add_argument("--reference", type=Path, default=SHARED_DATA / "references/hg38.2bit")
    parser.add_argument("--metadata", type=Path,
                        default=SHARED_DATA / "finaleDB/finaledb_real_metadata.csv")
    parser.add_argument("--fragments-dir", type=Path)
    parser.add_argument("--output", type=Path, default=MODEL_DIR / "left_end_integrated_gradients.png")
    parser.add_argument("--objective", choices=("truth", "predicted"), default="truth",
                        help="Base whose log probability is explained")
    parser.add_argument("--val-count", type=int, default=32, help="Held-out fragments to sample")
    parser.add_argument("--steps", type=int, default=32, help="Gauss–Legendre integration points")
    parser.add_argument("--window", type=int, default=50, help="Plot this many bp on either side")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if min(args.val_count, args.steps, args.batch_size) < 1 or args.window < max(TARGETS):
        parser.error("Counts and batch size must be positive, and the window must include +3 bp")
    return args


def integrated_gradients(model, ids, valid, targets, objective, steps):
    """Interpolate encoder inputs from a masked-context baseline."""
    rows = torch.arange(len(ids), device=ids.device)
    truth = ids[rows, targets]
    masked = ids.clone()
    masked[rows, targets] = MASK

    with torch.no_grad():
        original_logp = model(masked, valid)["logits"][rows, targets].log_softmax(dim=-1)
        bases = truth if objective == "truth" else original_logp.argmax(dim=-1)
        context = valid & (masked <= T)
        original, _ = model._validate_and_embed(masked, valid)
        baseline_ids = masked.masked_fill(context, MASK)
        baseline, _ = model._validate_and_embed(baseline_ids, valid)
        baseline_logp = model(baseline_ids, valid)["logits"][rows, targets].log_softmax(dim=-1)
        score_change = original_logp[rows, bases] - baseline_logp[rows, bases]
        delta = original - baseline

    # Interpolate after embedding normalization and keep the usual encoder path.
    embedding = baseline
    hook = model.embedding_dropout.register_forward_hook(lambda *_: embedding)
    try:
        nodes, weights = np.polynomial.legendre.leggauss(steps)
        integrated_gradient = torch.zeros_like(original)
        for node, weight in zip(nodes, weights):
            alpha = (float(node) + 1) / 2
            embedding = (baseline + alpha * delta).requires_grad_()
            logits = model(masked, valid)["logits"][rows, targets]
            score = logits.log_softmax(dim=-1)[rows, bases].sum()
            (gradient,) = torch.autograd.grad(score, embedding)
            integrated_gradient.add_(gradient, alpha=float(weight) / 2)
    finally:
        hook.remove()

    scores = (delta * integrated_gradient).sum(dim=-1)
    residual = (scores.sum(dim=-1) - score_change).abs()
    return scores, residual


def summarize(loader, model, args, device):
    offsets = torch.arange(-args.window, args.window + 1, device=device)
    shape = (len(TARGETS), len(offsets))
    totals = torch.zeros(shape, dtype=torch.float64, device=device)
    counts = torch.zeros(shape, dtype=torch.int64, device=device)
    errors = torch.zeros(len(TARGETS), dtype=torch.float64, device=device)
    fragments = 0
    for batch in loader:
        ids = restore_masked_bases(batch["input_ids"], batch["labels"]).to(device)
        valid = batch["attention_mask"].to(device).bool()
        cuts = ids.eq(CUT)
        left = cuts.long().argmax(dim=1)
        right = ids.shape[1] - 1 - cuts.flip(dims=(1,)).long().argmax(dim=1)
        cols = left[:, None] + offsets
        indices = cols.clamp(0, ids.shape[1] - 1)
        visible = (cols > 0) & (cols < right[:, None]) & (ids.gather(1, indices) <= T)

        for row, distance in enumerate(TARGETS):
            target = left + distance
            scores, residual = integrated_gradients(model, ids, valid, target,
                                                     args.objective, args.steps)
            context = visible & (offsets != distance)
            totals[row] += scores.gather(1, indices).masked_fill(~context, 0).sum(
                dim=0, dtype=torch.float64
            )
            counts[row] += context.sum(dim=0)
            errors[row] += residual.sum(dtype=torch.float64)
        fragments += len(ids)

    if not fragments:
        raise RuntimeError("The sampler returned no validation fragments")
    means = (totals / counts).cpu().numpy()
    return means, (errors / fragments).cpu().tolist(), fragments


def plot_heatmap(means, fragments, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    limit = np.nanmax(np.abs(means)) or 1.0
    fig, ax = plt.subplots(figsize=(11, 3), layout="constrained")
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#dddddd")
    image = ax.imshow(means, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto",
                      interpolation="nearest",
                      extent=(-args.window - 0.5, args.window + 0.5, 2.5, -0.5))
    ax.set(yticks=range(len(TARGETS)), yticklabels=[f"+{bp} bp" for bp in TARGETS],
           ylabel="Masked base",
           xlabel="Distance from left cut (bp)   ·   negative = flank, positive = inside",
           title=f"Left-end attribution across {fragments:,} held-out fragments")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True, symmetric=True))
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda value, _: "0 · left cut" if value == 0 else f"{value:g}"
    ))
    for row, bp in enumerate(TARGETS):
        ax.plot(bp, row, marker="x", color="#333333", markersize=4)
    base_label = "True" if args.objective == "truth" else "Predicted"
    fig.colorbar(image, ax=ax, label=f"Mean attribution to log P({base_label.lower()} base)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200)
    plt.close(fig)


def main():
    args = parse_args()
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    device = torch.device(device_name)
    model, config, saved_args = load_encoder(args.checkpoint, -1, device)
    if config.min_length < max(TARGETS):
        raise SystemExit("The checkpoint's minimum fragment length must include all targets")
    _, validation = load_metadata_paths(args.metadata, args.fragments_dir)
    dataset = make_dataset(validation, args.reference, config, saved_args,
                           count=args.val_count, seed=args.seed, index_open_errors_only=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate_fragments)
    print(f"Attributing {args.val_count:,} held-out fragments on {device}", flush=True)
    means, errors, fragments = summarize(loader, model, args, device)
    plot_heatmap(means, fragments, args)
    for bp, error in zip(TARGETS, errors):
        print(f"+{bp} bp mean absolute completeness residual: {error:.4g} log-probability units")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
