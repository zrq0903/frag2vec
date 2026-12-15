#!/usr/bin/env python3
"""Save 2D and 3D PCA scatter plots of fragment embeddings colored by length."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from linear_probes import DEFAULT_CHECKPOINT, POOLING_MODES, extract_features, load_encoder, make_dataset
from train_base import load_metadata_paths


SHARED_DATA = Path("/dcai/projects/iu_0082/shared_data")
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "output/embedding_pca.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                        help="Trusted local MLM checkpoint")
    parser.add_argument("--reference", type=Path, default=SHARED_DATA / "references/hg38.2bit")
    parser.add_argument("--metadata", type=Path,
                        default=SHARED_DATA / "finaleDB/finaledb_real_metadata.csv")
    parser.add_argument("--fragments-dir", type=Path, help="Override the metadata's fragment directory")
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--pooling", choices=POOLING_MODES, default="window_concat")
    parser.add_argument("--layer", type=int, default=11, help="Encoder layer, with 0 for input or -1 for last")
    parser.add_argument("--count", type=int, default=4_000, help="Number of fragments to plot")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="3D figure filename (e.g. PNG or PDF); the 2D figure adds _2d to the stem")
    parser.add_argument("--show", action="store_true", help="Open both plots on a desktop")
    args = parser.parse_args()
    if args.count < 4:
        parser.error("--count must be at least 4 for a 3D PCA")
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("--batch-size must be positive and --num-workers must be nonnegative")
    return args


def project_pca(embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use the centered embedding matrix, with length excluded from the fit."""
    if embeddings.shape[0] < 4 or embeddings.shape[1] < 3:
        raise ValueError("3D PCA requires at least four fragments and three embedding features")
    centered = embeddings.astype(np.float64)
    centered -= centered.mean(axis=0)
    vectors, singular_values, _ = np.linalg.svd(centered, full_matrices=False)
    variance = singular_values ** 2
    total_variance = variance.sum()
    if total_variance == 0:
        raise ValueError("All embeddings are identical; there is no variance to plot")
    coordinates = vectors[:, :3] * singular_values[:3]
    return coordinates, variance[:3] / total_variance


def plot_pca(coordinates, explained, lengths, args, layer):
    import matplotlib

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [f"PC{i} ({ratio:.1%} variance)" for i, ratio in enumerate(explained, 1)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output_2d = args.output.with_stem(f"{args.output.stem}_2d")
    figures = []
    for dimensions, output in ((3, args.output), (2, output_2d)):
        fig = plt.figure(figsize=(9, 7), layout="constrained")
        figures.append(fig)
        scatter_kwargs = {}
        if dimensions == 3:
            ax = fig.add_subplot(projection="3d")
            ax.set_zlabel(labels[2])
            scatter_kwargs["depthshade"] = False
        else:
            ax = fig.add_subplot()
        points = ax.scatter(
            *coordinates[:, :dimensions].T, c=lengths, cmap="viridis", s=12, alpha=0.8,
            linewidths=0, **scatter_kwargs,
        )
        ax.set(xlabel=labels[0], ylabel=labels[1])
        ax.set_title(f"Fragment embeddings · {args.pooling} · layer {layer}\n"
                     f"{len(lengths):,} fragments from the {args.split} split")
        fig.colorbar(points, ax=ax, label="Fragment length (bp)", shrink=0.72, pad=0.09)
        fig.savefig(output, dpi=200)
        print(f"PC1–PC{dimensions} explain {explained[:dimensions].sum():.1%} "
              f"of embedding variance. Wrote {output}.")
    if args.show:
        plt.show()
    for fig in figures:
        plt.close(fig)


def main() -> None:
    args = parse_args()
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    device = torch.device(device_name)

    encoder, config, saved_args = load_encoder(args.checkpoint, args.layer, device)
    layer = encoder.config.num_layers if args.layer == -1 else args.layer
    train_paths, val_paths = load_metadata_paths(args.metadata, args.fragments_dir)
    paths = val_paths if args.split == "val" else train_paths
    dataset = make_dataset(paths, args.reference, config, saved_args, count=args.count, seed=args.seed)
    print(f"Extracting {args.count:,} {args.split} embeddings on {device} "
          f"with {args.pooling} pooling at layer {layer}", flush=True)
    mode = args.pooling
    embeddings, lengths = extract_features(dataset, {"trained": encoder}, args, device, (mode,))
    coordinates, explained = project_pca(embeddings[mode, "trained"])
    plot_pca(coordinates, explained, lengths, args, layer)


if __name__ == "__main__":
    main()
