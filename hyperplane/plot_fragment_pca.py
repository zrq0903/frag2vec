#!/usr/bin/env python3
"""Plot PC1 and PC2 of fragment features from a saved motif-based run."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import CenteredNorm
import numpy as np
import torch

from learn_direction import Config, END_AND_FLANK, END_ONLY, extract_bag, mean, motif_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Saved learn_direction.py result")
    parser.add_argument("--specimens-per-group", type=int, default=3)
    parser.add_argument("--fragments-per-specimen", type=int, default=1000)
    parser.add_argument("--color-by-distance", action="store_true",
                        help="Color points by signed distance to the saved hyperplane")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.specimens_per_group, args.fragments_per_specimen) < 1:
        parser.error("Specimen and fragment counts must be positive")

    result = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    mode = result["mode"]
    if mode not in (END_ONLY, END_AND_FLANK):
        parser.error("This plot requires a saved length and motif model")
    run = SimpleNamespace(**result["args"])
    config = Config(**result["fragment_config"])
    splits = mean.load_samples(Path(run.metadata), Path(run.fragments_dir) if run.fragments_dir else None)
    labels = mean.task_labels(splits, ("a",))["a", "cancer"]
    rng = np.random.default_rng(run.seed)
    device = torch.device("cpu")
    groups = [
        ("Healthy training", "train", 0, "#657688"),
        ("Healthy validation", "val", 0, "#157f77"),
        ("Cancer validation", "val", 1, "#ba5236"),
    ]

    features = []
    genome = mean.Genome(run.reference)
    try:
        cache = mean.ReferenceCache(genome, config.reference_cache_bp)
        for label, split, target, _ in groups:
            eligible = np.flatnonzero(labels[split] == target)
            indices = rng.choice(eligible, min(len(eligible), args.specimens_per_group), replace=False)
            specimens = []
            for index in indices:
                sample = splits[split][index]
                fragments = mean.sample_fragments(
                    sample.path, cache, config, args.fragments_per_specimen, run.seed,
                    result["autosomes_only"],
                )
                if not fragments:
                    raise ValueError(f"No eligible fragments in {sample.path}")
                bag = extract_bag(fragments, None, config, (mode,), run, device)
                specimens.append(motif_features(bag, mode, config).numpy())
                print(f"{label} specimen {len(specimens)}/{len(indices)}", flush=True)
            features.append(np.concatenate(specimens).astype(np.float64))
    finally:
        genome.close()

    training = features[0]
    center = training.mean(axis=0)
    centered = training - center
    variances, components = np.linalg.eigh(centered.T @ centered)
    if variances[-2] <= np.finfo(variances.dtype).eps * variances[-1]:
        raise ValueError("The sampled healthy training fragments have fewer than two components")
    explained = 100 * variances[:-3:-1] / variances.sum()
    basis = components[:, :-3:-1]

    coordinates = [(group - center) @ basis for group in features]
    xlabel = f"PC1 ({explained[0]:.1f}% of training variance)"
    ylabel = f"PC2 ({explained[1]:.1f}% of training variance)"
    if args.color_by_distance:
        direction = result["direction"].numpy()
        offset = result["hyperplane_offset"]
        distances = [group @ direction - offset for group in features]
        fig = plot_signed_distances(groups, coordinates, distances, xlabel, ylabel)
        suffix = "_pca_hyperplane_distance.png"
    else:
        fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
        for (label, _, _, color), points in zip(groups, coordinates):
            ax.scatter(*points.T, s=9, alpha=0.28, linewidths=0, color=color,
                       label=f"{label} ({len(points):,} fragments)")
        ax.set(title="PCA of fragment length and motif features", xlabel=xlabel, ylabel=ylabel)
        ax.legend(loc="best", markerscale=2)
        suffix = "_pca.png"
    output = args.output or args.checkpoint.with_name(f"{args.checkpoint.stem}{suffix}")
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved {output}")


def plot_signed_distances(groups, coordinates, distances, xlabel, ylabel):
    limit = max(np.abs(values).max() for values in distances)
    norm = CenteredNorm(vcenter=0, halfrange=max(limit, np.finfo(float).eps))
    fig, axes = plt.subplots(1, len(groups), figsize=(12, 4.5), sharex=True, sharey=True,
                             layout="constrained")
    for ax, (label, _, _, _), points, values in zip(axes, groups, coordinates, distances):
        dots = ax.scatter(*points.T, c=values, cmap="RdBu_r", norm=norm, s=10, linewidths=0)
        ax.set_title(f"{label} ({len(points):,} fragments)")
    axes[0].set_ylabel(ylabel)
    fig.supxlabel(xlabel)
    fig.suptitle("Fragment PCA colored by distance to the learned hyperplane")
    fig.colorbar(dots, ax=axes, label="Signed distance to hyperplane", shrink=0.9)
    return fig


if __name__ == "__main__":
    main()
