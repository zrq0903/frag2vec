#!/usr/bin/env python3
"""Learn a fragment projection for pan-cancer detection on FinaleDB.

Fit one direction per feature mode using sample-level binary cross-entropy.
Save each direction, its healthy score reference, and a visualization.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import product
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "MIL"))
import mean_pooling as mean
from gated_attn import save_atomic
from preprocess import Config


DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / "output/fragment_mlm_2/best.pt"
WINDOW = "window_concat"
END_ONLY = "length_end_motif"
END_AND_FLANK = "length_end_and_flank_motifs"
MOTIFS = tuple("".join(bases) for bases in product("ACGT", repeat=4))
MOTIF_POSITIONS = ("left end", "right end", "left flank", "right flank")
WINDOW_PARTS = ("left flank", "body 1", "body 2", "body 3", "right flank",
                "CLS", "left CUT", "right CUT")


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--metadata", type=Path, required=True, help="FinaleDB metadata CSV")
    parser.add_argument("--fragments-dir", type=Path, help="Defaults to fragments/ next to the CSV")
    parser.add_argument("--reference", required=True, help="Indexed hg38 FASTA or hg38.2bit")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                        help="Trusted local MLM checkpoint for window_concat")
    parser.add_argument("--layer", type=int, default=-1, help="Encoder layer (-1 for last)")
    parser.add_argument("--mode", choices=("both", END_AND_FLANK, WINDOW, END_ONLY),
                        default="both", help="Both runs length/end/flank motifs and window_concat")
    parser.add_argument("--fragments-per-sample", type=int, default=50_000)
    parser.add_argument("--reference-fragments-per-sample", type=int, default=100,
                        help="Maximum reference fragments drawn from each healthy training sample")
    parser.add_argument("--score", choices=("wasserstein", "signed-wasserstein"),
                        default="wasserstein",
                        help="Specimen score; the signed variant uses the sign of the projected mean shift")
    parser.add_argument("--batch-size", type=int, default=64, help="Fragment encoder batch size")
    parser.add_argument("--bags-per-step", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--scratch-dir", type=Path,
                        help="Parent for temporary feature bags (system temp directory by default)")
    parser.add_argument("--output-dir", type=Path, default=Path("learned-directions"))
    args = parser.parse_args()
    if min(args.fragments_per_sample, args.reference_fragments_per_sample,
           args.batch_size, args.bags_per_step, args.epochs) < 1 or args.seed < 0:
        parser.error("Counts must be positive and seed must be nonnegative")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requires an available CUDA device")
    return args


def wasserstein_1(scores, reference, *, signed=False):
    """Integrate the absolute empirical CDF gap, allowing unequal bag sizes."""
    values, order = torch.cat((scores, reference)).sort()
    jumps = torch.cat((torch.full_like(scores, 1 / scores.numel()),
                       torch.full_like(reference, -1 / reference.numel())))
    cdf_gap = jumps[order].cumsum(dim=0)[:-1]
    distance = (values.diff() * cdf_gap.abs()).sum()
    if signed:
        mean_shift = scores.mean() - reference.mean()
        return mean_shift.sign() * distance
    return distance


class DirectionClassifier(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.weights = nn.Parameter(F.normalize(torch.randn(feature_dim), dim=0))
        self.log_slope = nn.Parameter(torch.zeros(()))
        self.intercept = nn.Parameter(torch.zeros(()))

    def direction(self):
        return F.normalize(self.weights, dim=0)

    def forward(self, distance):
        return F.softplus(self.log_slope) * distance + self.intercept


@torch.no_grad()
def extract_bag(fragments, encoder, config, modes, args, device):
    bag = {}
    if any(mode != WINDOW for mode in modes):
        bag["lengths"] = torch.tensor([length for _, length in fragments], dtype=torch.float32)
        bag["motifs"] = torch.from_numpy(
            mean.fragment_motif_codes(fragments, config.flank).astype(np.uint8)
        )
    if WINDOW in modes:
        for start in range(0, len(fragments), args.batch_size):
            batch = fragments[start:start + args.batch_size]
            inputs = pad_sequence([torch.from_numpy(ids) for ids, _ in batch],
                                  batch_first=True, padding_value=mean.PAD)
            inputs = inputs.to(device=device, dtype=torch.long)
            values = encoder.extract_embeddings_by_pooling(
                inputs, inputs.ne(mean.PAD), layer=args.layer, pooling_modes=(WINDOW,)
            )[WINDOW]
            if WINDOW not in bag:
                bag[WINDOW] = torch.empty((len(fragments), values.shape[1]), dtype=torch.float32)
            bag[WINDOW][start:start + len(batch)] = values.cpu()
    return bag


def length_transform(config):
    return ((config.min_length + config.max_length) / 2,
            max((config.max_length - config.min_length) / 2, 1))


def read_features(path, mode, config, device):
    bag = torch.load(path, map_location=device, weights_only=True)
    if mode == WINDOW:
        return bag[WINDOW]
    return motif_features(bag, mode, config)


def motif_features(bag, mode, config):
    positions = 1 if mode == END_ONLY else 4
    lengths = bag["lengths"]
    center, scale = length_transform(config)
    features = lengths.new_zeros((len(lengths), 1 + 256 * positions))
    features[:, 0] = (lengths - center) / scale
    columns = bag["motifs"][:, :positions].long()
    columns += 1 + 256 * torch.arange(positions, device=lengths.device)
    return features.scatter_(1, columns, 1.0)


def feature_names(mode, dimension):
    if mode == WINDOW:
        hidden_size = dimension // len(WINDOW_PARTS)
        return [f"{part} component {i}" for part in WINDOW_PARTS for i in range(hidden_size)]
    positions = MOTIF_POSITIONS[:1] if mode == END_ONLY else MOTIF_POSITIONS
    return ["fragment length (bp)",
            *(f"{position} {motif}" for position in positions for motif in MOTIFS)]


def training_reference(paths, labels, mode, config, args, device):
    """Draw a bounded pool from healthy training bags and retain specimen membership."""
    rng = np.random.default_rng(args.seed)
    fragments, owners = [], []
    for index in np.flatnonzero(labels == 0):
        features = read_features(paths[index], mode, config, device)
        indices = rng.choice(len(features), min(len(features), args.reference_fragments_per_sample),
                             replace=False)
        fragments.append(features[torch.as_tensor(indices, device=device)])
        owners.extend([index] * len(indices))
    return torch.cat(fragments), torch.tensor(owners, device=device)


def fit_direction(train_paths, labels, reference, owners, mode, config, args, device):
    torch.manual_seed(args.seed)
    model = DirectionClassifier(reference.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    rng = np.random.default_rng(args.seed)
    targets = torch.as_tensor(labels, dtype=torch.float32, device=device)
    signed = args.score == "signed-wasserstein"
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(labels))
        epoch_loss = torch.zeros((), device=device)
        for start in range(0, len(order), args.bags_per_step):
            group = order[start:start + args.bags_per_step]
            optimizer.zero_grad(set_to_none=True)
            direction = model.direction()
            reference_scores = reference @ direction
            scores = []
            for index in group:
                features = read_features(train_paths[index], mode, config, device)
                # Exclude a healthy specimen's own fragments from its training reference.
                comparison = reference_scores[owners != index] if labels[index] == 0 else reference_scores
                scores.append(wasserstein_1(features @ direction, comparison, signed=signed))
            logits = model(torch.stack(scores))
            loss = F.binary_cross_entropy_with_logits(
                logits, targets[torch.as_tensor(group, device=device)]
            )
            loss.backward()
            optimizer.step()
            epoch_loss += loss.detach() * len(group)
        print(f"{mode} epoch {epoch}/{args.epochs}  train BCE {epoch_loss.item() / len(labels):.5f}",
              flush=True)
    return model


@torch.no_grad()
def evaluate(paths, labels, model, reference_scores, direction, mode, config, device, *, signed=False):
    scores = torch.stack([
        wasserstein_1(
            read_features(path, mode, config, device) @ direction, reference_scores, signed=signed,
        )
        for path in paths
    ])
    logits = model(scores)
    loss = F.binary_cross_entropy_with_logits(
        logits, torch.as_tensor(labels, dtype=torch.float32, device=device)
    )
    specimen_scores = scores.cpu().numpy()
    auc = mean.binary_auc(labels == 1, specimen_scores)
    return specimen_scores, float(auc), loss.item()


def plot_direction(path, mode, names, direction, level, reference, examples, config):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    weights = direction.numpy().astype(np.float64)
    center = reference.mean(dim=0).numpy()
    if mode == WINDOW:
        axes = np.argsort(-np.abs(weights))[:2]
    else:
        observed = np.flatnonzero(center[1:] > 0) + 1
        axes = np.array([0, observed[np.abs(weights[observed]).argmax()]])
    coefficients = weights[axes]

    fig, (plane, distributions) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    plane.set(xlabel=names[axes[0]], ylabel=names[axes[1]],
              title="Fragment hyperplane slice")
    low, high = np.quantile(reference[:, axes].numpy(), [0.01, 0.99], axis=0)
    if mode != WINDOW:
        low[1], high[1] = 0, 1
    if coefficients.any():
        # Find a point on the slice with all other features fixed at their healthy means.
        intercept = level - center @ weights
        point = center[axes] + coefficients * float(intercept) / (coefficients @ coefficients)
        tangent = np.array([-coefficients[1], coefficients[0]])
        low = np.minimum(low, point)
        high = np.maximum(high, point)
        if mode != WINDOW:
            length_center, length_scale = length_transform(config)
            point[0] = point[0] * length_scale + length_center
            tangent[0] *= length_scale
        plane.axline(point, point + tangent, color="#176b87", linewidth=2)
    if mode != WINDOW:
        length_center, length_scale = length_transform(config)
        low[0] = low[0] * length_scale + length_center
        high[0] = high[0] * length_scale + length_center
    margin = np.where(high > low, 0.08 * (high - low), 0.5)
    plane.set(xlim=(low[0] - margin[0], high[0] + margin[0]),
              ylim=(low[1] - margin[1], high[1] + margin[1]))

    lower = min(scores.min() for _, scores in examples)
    upper = max(scores.max() for _, scores in examples)
    for label, scores in examples:
        values = np.sort(scores)
        probabilities = np.arange(1, len(values) + 1) / len(values)
        distributions.step(np.r_[lower, values, upper], np.r_[0, probabilities, 1],
                           where="post", label=label)
    distributions.set(title="Projected fragment score distributions",
                      xlabel="Projection score", ylabel="Cumulative fraction")
    distributions.legend(loc="best")
    fig.savefig(path, dpi=160)
    plt.close(fig)


@torch.no_grad()
def save_result(model, reference, val_paths, labels, mode, config, autosomes_only, args, device):
    direction = model.direction()
    reference_scores = reference @ direction
    level = float(torch.quantile(reference_scores, 0.5))
    signed = args.score == "signed-wasserstein"
    specimen_scores, auc, loss = evaluate(
        val_paths, labels, model, reference_scores, direction, mode, config, device, signed=signed,
    )
    names = feature_names(mode, len(direction))
    suffix = "_signed_wasserstein" if signed else ""
    output = args.output_dir / f"{mode}{suffix}.pt"
    save_atomic({
        "mode": mode,
        "direction": direction.cpu(),
        "feature_names": names,
        "hyperplane_offset": level,
        "reference_scores": reference_scores.sort().values.cpu(),
        "classifier_slope": F.softplus(model.log_slope).item(),
        "classifier_intercept": model.intercept.item(),
        "fragment_config": asdict(config),
        "length_transform": length_transform(config),
        "autosomes_only": autosomes_only,
        "validation_auc": auc,
        "validation_bce": loss,
        "args": {key: str(value) if isinstance(value, Path) else value
                 for key, value in vars(args).items()},
    }, output)
    examples = [("Healthy training reference", reference_scores.cpu().numpy())]
    for target, label in ((0, "Healthy validation sample"), (1, "Cancer validation sample")):
        eligible = np.flatnonzero(labels == target)
        group_scores = specimen_scores[eligible]
        index = eligible[np.abs(group_scores - np.median(group_scores)).argmin()]
        scores = read_features(val_paths[index], mode, config, device) @ direction
        examples.append((label, scores.cpu().numpy()))
    figure = output.with_suffix(".png")
    plot_direction(figure, mode, names, direction.cpu(), level, reference.cpu(), examples, config)
    print(f"{mode} validation ROC AUC {auc:.5f}  BCE {loss:.5f}\n"
          f"Saved {output} and {figure}", flush=True)


def main():
    args = parse_args()
    modes = (END_AND_FLANK, WINDOW) if args.mode == "both" else (args.mode,)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if (
        args.device == "auto"
    ) else torch.device(args.device)
    splits = mean.load_samples(args.metadata, args.fragments_dir)
    labels = mean.task_labels(splits, ("a",))["a", "cancer"]
    if np.count_nonzero(labels["train"] == 0) < 2:
        raise ValueError("Leave-one-out training requires at least two healthy training samples")
    if WINDOW in modes:
        encoder, config, autosomes_only = mean.load_frozen_encoder(args, device)
    else:
        encoder, config, autosomes_only = None, Config(reverse_complement_prob=0), True
    if any(mode != WINDOW for mode in modes) and min(config.flank, config.min_length) < 4:
        raise ValueError("Motif features require at least four bases at each end and flank")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="frag2vec-direction-", dir=args.scratch_dir) as scratch:
        paths = {split: [] for split in splits}
        genome = mean.Genome(args.reference)
        try:
            cache = mean.ReferenceCache(genome, config.reference_cache_bp)
            for split, samples in splits.items():
                for index, sample in enumerate(samples):
                    fragments = mean.sample_fragments(
                        sample.path, cache, config, args.fragments_per_sample, args.seed, autosomes_only
                    )
                    if not fragments:
                        raise ValueError(f"No eligible fragments in {sample.path}")
                    bag = extract_bag(fragments, encoder, config, modes, args, device)
                    path = Path(scratch) / f"{split}-{index}.pt"
                    # Keep modes in separate files so training reads only the needed features.
                    if WINDOW in modes and len(modes) > 1:
                        torch.save({WINDOW: bag.pop(WINDOW)}, path.with_suffix(".window.pt"))
                    torch.save(bag, path)
                    paths[split].append(path)
                    if (index + 1) % 25 == 0 or index + 1 == len(samples):
                        print(f"Extracted {split} fragments for {index + 1}/{len(samples)} samples",
                              flush=True)
        finally:
            genome.close()
        del encoder

        for mode in modes:
            train_paths, val_paths = paths["train"], paths["val"]
            if mode == WINDOW and len(modes) > 1:
                train_paths = [path.with_suffix(".window.pt") for path in train_paths]
                val_paths = [path.with_suffix(".window.pt") for path in val_paths]
            reference, owners = training_reference(
                train_paths, labels["train"], mode, config, args, device
            )
            model = fit_direction(
                train_paths, labels["train"], reference, owners, mode, config, args, device
            )
            save_result(model, reference, val_paths, labels["val"], mode, config,
                        autosomes_only, args, device)


if __name__ == "__main__":
    main()
