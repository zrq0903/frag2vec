#!/usr/bin/env python3
"""Compare saved fragment projection score distributions across tumor fractions."""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import torch

from learn_direction import Config, END_AND_FLANK, END_ONLY, extract_bag, mean, motif_features


def validation_tumor_fractions(metadata, directory):
    fractions = {}
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["base_model_split"].strip() != "val":
                continue
            try:
                fraction = float(row["ichorcna_tf"])
            except (TypeError, ValueError):
                continue
            if 0 <= fraction <= 1:
                fractions[directory / row["hg38_frag_filename"].strip()] = fraction
    return fractions


def plot_ecdf(ax, scores, bounds, **style):
    ordered = np.sort(scores)
    probabilities = np.arange(1, len(ordered) + 1) / len(ordered)
    ax.step(np.r_[bounds[0], ordered, bounds[1]], np.r_[0, probabilities, 1],
            where="post", **style)


def score_specimens(samples, label, cache, config, mode, run, result, fragment_count):
    scores = []
    device = torch.device("cpu")
    for index, sample in enumerate(samples, 1):
        fragments = mean.sample_fragments(
            sample.path, cache, config, fragment_count, run.seed, result["autosomes_only"],
        )
        if not fragments:
            raise ValueError(f"No eligible fragments in {sample.path}")
        bag = extract_bag(fragments, None, config, (mode,), run, device)
        features = motif_features(bag, mode, config)
        scores.append((features @ result["direction"]).numpy())
        if index % 10 == 0 or index == len(samples):
            print(f"{label} specimen {index}/{len(samples)}", flush=True)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Saved learn_direction.py result")
    parser.add_argument("--specimens-per-band", type=int,
                        help="Randomly cap each band at this many specimens (default: all)")
    parser.add_argument("--fragments-per-specimen", type=int, default=2000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.specimens_per_band is not None and args.specimens_per_band < 1:
        parser.error("Specimen count must be positive")
    if args.fragments_per_specimen < 1:
        parser.error("Fragment count must be positive")

    result = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    mode = result["mode"]
    if mode not in (END_ONLY, END_AND_FLANK):
        parser.error("This plot requires a saved length and motif model")
    run = SimpleNamespace(**result["args"])
    config = Config(**result["fragment_config"])
    metadata = Path(run.metadata)
    directory = Path(run.fragments_dir) if run.fragments_dir else metadata.parent / "fragments"
    samples = mean.load_samples(metadata, directory)["val"]
    fractions = validation_tumor_fractions(metadata, directory)
    healthy_samples = [sample for sample in samples if sample.kind == "healthy"]
    cancer_samples = [sample for sample in samples if sample.kind != "healthy" and sample.path in fractions]
    if not cancer_samples:
        raise ValueError("No cancer validation specimens with usable ichorCNA tumor fractions")
    bands = [
        (0, 0.01, "0–<1%", "#3d81a9"),
        (0.01, 0.05, "1–<5%", "#14866f"),
        (0.05, 0.10, "5–<10%", "#a56305"),
        (0.10, np.inf, "≥10%", "#9a477e"),
    ]

    rng = np.random.default_rng(run.seed)
    scores_by_band = []
    genome = mean.Genome(run.reference)
    try:
        cache = mean.ReferenceCache(genome, config.reference_cache_bp)
        for lower, upper, label, color in bands:
            eligible = [sample for sample in cancer_samples if lower <= fractions[sample.path] < upper]
            selected = eligible
            if args.specimens_per_band is not None and args.specimens_per_band < len(eligible):
                indices = rng.choice(len(eligible), args.specimens_per_band, replace=False)
                selected = [eligible[index] for index in indices]
            if selected:
                specimen_scores = score_specimens(
                    selected, label, cache, config, mode, run, result, args.fragments_per_specimen,
                )
                scores_by_band.append((label, color, len(eligible), specimen_scores))
        if healthy_samples:
            healthy_scores = score_specimens(
                healthy_samples, "Healthy validation", cache, config, mode, run, result,
                args.fragments_per_specimen,
            )
            scores_by_band.append(("Healthy validation", "#4d535b", len(healthy_samples), healthy_scores))
    finally:
        genome.close()

    healthy = result["reference_scores"].numpy()
    all_scores = [healthy, *(scores for _, _, _, band in scores_by_band for scores in band)]
    bounds = (min(scores.min() for scores in all_scores), max(scores.max() for scores in all_scores))
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for label, color, eligible_count, specimens in scores_by_band:
        opacity = min(0.16, 2 / len(specimens))
        for scores in specimens:
            plot_ecdf(ax, scores, bounds, color=color, alpha=opacity, linewidth=1)
    for label, color, eligible_count, specimens in scores_by_band:
        grid = np.unique(np.concatenate([np.asarray(bounds), *specimens]))
        cdfs = [np.searchsorted(np.sort(scores), grid, side="right") / len(scores)
                for scores in specimens]
        count = f"{len(specimens)}"
        if len(specimens) != eligible_count:
            count += f" of {eligible_count}"
        ax.step(grid, np.mean(cdfs, axis=0), where="post", linewidth=2, color=color,
                label=f"{label} (n = {count})")
    plot_ecdf(ax, healthy, bounds, color="#313843", linestyle="--", linewidth=2,
              label="Healthy training reference")
    ax.set(title="Projected fragment scores by estimated tumor fraction",
           xlabel="Learned projection score", ylabel="Cumulative fraction")
    ax.legend(loc="upper left")
    output = args.output or args.checkpoint.with_name(f"{args.checkpoint.stem}_tumor_fraction_ecdf.png")
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
