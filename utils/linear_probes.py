#!/usr/bin/env python3
"""Measure how well frozen fragment embeddings linearly predict length in bp.

Fit ridge regression on one set of fragment files and evaluate on another.
The encoder receives unmasked sequences with the usual CUT markers and flanks.

Example::

    python linear_probes.py --reference /path/to/hg38.2bit \
        --metadata /path/to/finaledb_real_metadata.csv \
        --pooling all --random-baseline
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from models import FragmentMLM, FragmentModelConfig, restore_masked_bases
from preprocess import Config, IndexedFragmentMLMDataset, collate_fragments
from train_base import load_metadata_paths


DEFAULT_CHECKPOINT = Path(__file__).resolve().parent.parent / "output/fragment_mlm/best.pt"
POOLING_MODES = ("cls", "mean", "mean_body", "cuts_concat", "cuts_body_concat", "window_concat")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                        help="Trusted local MLM checkpoint")
    parser.add_argument("--reference", required=True, help="hg38.2bit or indexed hg38 FASTA")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--metadata", type=Path, help="CSV with base_model_split and hg38_frag_filename")
    source.add_argument("--train-frags", nargs="+", help="Training fragment files or quoted globs")
    parser.add_argument("--val-frags", nargs="+", help="Held-out fragment files or quoted globs")
    parser.add_argument("--fragments-dir", type=Path, help="Override the metadata's fragment directory")
    parser.add_argument("--pooling", choices=(*POOLING_MODES, "all"), default="cuts_body_concat",
                        help="Pooling mode, or all five modes on the same fragments")
    parser.add_argument("--layer", type=int, default=-1, help="Encoder layer, with 0 for input or -1 for last")
    parser.add_argument("--train-count", type=int, default=10_000, help="Training fragments to sample")
    parser.add_argument("--val-count", type=int, default=2_000, help="Held-out fragments to sample")
    parser.add_argument("--alpha", type=float, default=1.0, help="L2 ridge penalty on probe weights")
    parser.add_argument("--random-baseline", action="store_true",
                        help="Also probe a randomly initialized encoder of the same architecture")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.metadata and args.val_frags:
        parser.error("--metadata supplies both splits; omit --val-frags")
    if args.train_frags and (not args.val_frags or args.fragments_dir):
        parser.error("--train-frags requires --val-frags and cannot use --fragments-dir")
    if min(args.train_count, args.val_count) < 2:
        parser.error("--train-count and --val-count must be at least 2")
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("--batch-size must be positive and --num-workers must be nonnegative")
    if not np.isfinite(args.alpha) or args.alpha <= 0:
        parser.error("--alpha must be finite and positive")
    return args


def make_dataset(paths, reference, config, saved_args, *, count, seed, index_open_errors_only=False):
    return IndexedFragmentMLMDataset(
        paths, reference, config=config, seed=seed, fragments_per_epoch=count,
        fragments_per_visit=saved_args.get("fragments_per_visit", 8),
        regions_per_visit=saved_args.get("regions_per_visit", 4),
        region_bp=saved_args.get("region_bp", 2_000),
        max_open_files=saved_args.get("max_open_files", 16),
        autosomes_only=not saved_args.get("include_sex_chromosomes", False),
        index_open_errors_only=index_open_errors_only,
    )


def load_encoder(checkpoint_path, layer, device):
    # Training checkpoints include preprocessing arguments and optimizer state.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=False)
    model_config = FragmentModelConfig(**checkpoint["model_config"])
    if not -1 <= layer <= model_config.num_layers:
        raise SystemExit(f"--layer must be -1 or 0..{model_config.num_layers}")
    saved_args = checkpoint.get("train_args", {})
    config = Config(
        min_length=saved_args.get("min_length", 70),
        max_length=saved_args.get("max_length", 270),
        flank=saved_args.get("flank", 50),
        min_mapq=saved_args.get("min_mapq"),
        reverse_complement_prob=0.0,
    )
    encoder = FragmentMLM(model_config)
    encoder.load_state_dict(checkpoint["model"])
    return encoder.to(device).eval(), config, saved_args


@torch.inference_mode()
def extract_features(dataset, models, args, device, pooling_modes):
    workers = min(args.num_workers, len(dataset.paths), dataset.fragments_per_epoch)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, num_workers=workers,
        collate_fn=collate_fragments, pin_memory=device.type == "cuda",
    )
    features = {(mode, name): [] for mode in pooling_modes for name in models}
    lengths = []
    for batch in loader:
        ids = restore_masked_bases(batch["input_ids"], batch["labels"]).to(device)
        attention = batch["attention_mask"].to(device)
        for name, model in models.items():
            by_mode = model.extract_embeddings_by_pooling(
                ids, attention, layer=args.layer, pooling_modes=pooling_modes
            )
            for mode, embeddings in by_mode.items():
                features[mode, name].append(embeddings.float().cpu().numpy())
        lengths.append(batch["fragment_length"].numpy())
    if not lengths:
        raise RuntimeError("The sampler returned no fragments")
    targets = np.concatenate(lengths).astype(np.float64)
    if len(targets) < 2:
        raise RuntimeError("At least two fragments are required per split")
    return {name: np.concatenate(batches) for name, batches in features.items()}, targets


def ridge_predict(train, lengths, validation, alpha):
    features = train.astype(np.float64)
    feature_mean = features.mean(axis=0)
    features -= feature_mean
    length_mean = lengths.mean()
    gram = features.T @ features
    gram.flat[::gram.shape[0] + 1] += alpha
    weights = np.linalg.solve(gram, features.T @ (lengths - length_mean))
    return (validation - feature_mean) @ weights + length_mean


def report(name, predictions, targets):
    error = predictions - targets
    squared_error = np.sum(error ** 2)
    total_variation = np.sum((targets - targets.mean()) ** 2)
    r2 = f"{1 - squared_error / total_variation:.4f}" if total_variation else "n/a"
    print(f"{name:<20} {np.mean(np.abs(error)):>10.2f} "
          f"{np.sqrt(squared_error / len(targets)):>10.2f} {r2:>10}")


def main() -> None:
    args = parse_args()
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    torch.manual_seed(args.seed)

    encoder, config, saved_args = load_encoder(args.checkpoint, args.layer, device)
    models = {"trained encoder": encoder}
    if args.random_baseline:
        models["random encoder"] = FragmentMLM(encoder.config).to(device).eval()

    if args.metadata:
        train_paths, val_paths = load_metadata_paths(args.metadata, args.fragments_dir)
    else:
        train_paths, val_paths = args.train_frags, args.val_frags
    train_ds = make_dataset(train_paths, args.reference, config, saved_args,
                            count=args.train_count, seed=args.seed)
    val_ds = make_dataset(val_paths, args.reference, config, saved_args,
                          count=args.val_count, seed=args.seed + 1)
    # Match the sample_id convention used by preprocessing and catch symlink aliases.
    train_samples = {Path(p).name.split(".")[0] for p in train_ds.paths}
    val_samples = {Path(p).name.split(".")[0] for p in val_ds.paths}
    if train_samples & val_samples or (
        {Path(p).resolve() for p in train_ds.paths} & {Path(p).resolve() for p in val_ds.paths}
    ):
        raise SystemExit("Training and validation fragment files must come from disjoint samples")

    print(f"Pooling={args.pooling}, layer={args.layer}, device={device}, alpha={args.alpha:g}", flush=True)
    pooling_modes = POOLING_MODES if args.pooling == "all" else (args.pooling,)
    print(f"Extracting training embeddings from {len(train_ds.paths):,} files", flush=True)
    train, train_lengths = extract_features(train_ds, models, args, device, pooling_modes)
    print(f"Extracting validation embeddings from {len(val_ds.paths):,} files", flush=True)
    val, val_lengths = extract_features(val_ds, models, args, device, pooling_modes)
    print(f"Fit on {len(train_lengths):,} fragments, evaluated on {len(val_lengths):,} held-out fragments.")
    baseline = np.full(val_lengths.shape, train_lengths.mean())
    for mode in pooling_modes:
        print(f"\n{mode} ({train[mode, 'trained encoder'].shape[1]:,} features)")
        print(f"{'Model':<20} {'MAE (bp)':>10} {'RMSE (bp)':>10} {'R²':>10}")
        report("train-mean baseline", baseline, val_lengths)
        for name in models:
            predictions = ridge_predict(train[mode, name], train_lengths, val[mode, name], args.alpha)
            report(name, predictions, val_lengths)


if __name__ == "__main__":
    main()
