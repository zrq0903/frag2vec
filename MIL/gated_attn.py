#!/usr/bin/env python3
"""Train gated-attention MIL with elastic-net classifier heads.

Evaluate pan-cancer detection, per-type detection against healthy controls, and
per-type discrimination against other cancers. Use the same split, sampling,
frozen encoder, and motif definitions as mean pooling.
"""

from __future__ import annotations

import argparse
from hashlib import blake2b
from math import cos, pi
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import numpy as np
import torch
from torch import nn
from torch import distributed as dist
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

if __package__:
    from . import mean_pooling as mean
else:
    import mean_pooling as mean


class GatedAttentionMIL(nn.Module):
    """Pool a fragment bag with the tanh–sigmoid gate used by LEAF-1."""

    def __init__(self, feature_dim, attention_dim, projection_dim):
        super().__init__()
        self.projection = nn.Identity()
        if projection_dim:
            linear = nn.Linear(feature_dim, projection_dim)
            nn.init.xavier_uniform_(linear.weight, gain=0.5)
            nn.init.zeros_(linear.bias)
            self.projection = nn.Sequential(linear, nn.LayerNorm(projection_dim))
            feature_dim = projection_dim
        self.value = nn.Linear(feature_dim, attention_dim)
        self.gate = nn.Linear(feature_dim, attention_dim)
        self.score = nn.Linear(attention_dim, 1, bias=False)
        self.classifier = nn.Linear(feature_dim, 2)
        nn.init.zeros_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, fragments):
        fragments = self.projection(fragments)
        gated = self.value(fragments).tanh() * self.gate(fragments).sigmoid()
        logits = self.score(gated).squeeze(-1)
        weights = logits.softmax(dim=0)
        sample = (weights @ fragments) * weights.square().sum().rsqrt()
        return self.classifier(sample)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    mean.add_common_args(parser)
    parser.add_argument("--epochs", type=int, default=100, help="Maximum training epochs")
    parser.add_argument("--attention-dim", type=int, default=32)
    parser.add_argument("--projection-dim", type=int, default=256,
                        help="Linear projection with layer normalization (0 disables projection)")
    parser.add_argument("--bags-per-step", type=int,
                        help="Global bags per optimizer step (default: max of 8 and worker count)")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--min-learning-rate", type=float, default=5e-6)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--plateau-epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--min-auc-improvement", type=float, default=0.005)
    parser.add_argument("--bag-cache", type=Path,
                        help="Directory for reusable frozen feature bags (large; disabled by default)")
    parser.add_argument("--output", type=Path, help="Path to save the best gated MIL checkpoints")
    args = parser.parse_args()
    mean.validate_common_args(parser, args)
    if min(args.epochs, args.attention_dim, args.patience) < 1 or (
        args.bags_per_step is not None and args.bags_per_step < 1
    ):
        parser.error("Counts and sizes must be positive")
    if min(args.projection_dim, args.warmup_epochs, args.plateau_epochs) < 0:
        parser.error("Projection dimension, warmup epochs, and plateau epochs must be nonnegative")
    if (not np.isfinite(args.learning_rate)
            or not 0 < args.min_learning_rate <= args.learning_rate):
        parser.error("Learning rates must be finite, positive, and ordered")
    if not 0 <= args.min_auc_improvement <= 1:
        parser.error("Minimum AUC improvement must be between 0 and 1")
    return args


@torch.no_grad()
def extract_bag(fragments, encoder, config, batch_size, layer, device):
    """Encode one sample and retain its fragment features for attention."""
    bags = {}
    motif_codes = []
    fragment_lengths = []
    length_center = (config.min_length + config.max_length) / 2
    length_scale = max((config.max_length - config.min_length) / 2, 1)
    for start in range(0, len(fragments), batch_size):
        batch = fragments[start:start + batch_size]
        tokens = [torch.from_numpy(ids) for ids, _ in batch]
        inputs = pad_sequence(tokens, batch_first=True, padding_value=mean.PAD).to(
            device=device, dtype=torch.long
        )
        features = encoder.extract_embeddings_by_pooling(
            inputs, inputs.ne(mean.PAD), layer=layer, pooling_modes=mean.POOLING_MODES
        )
        motif_codes.append(mean.fragment_motif_codes(batch, config.flank).astype(np.uint8))
        fragment_lengths.extend(length for _, length in batch)

        for mode, values in features.items():
            if mode not in bags:
                bags[mode] = torch.empty((len(fragments), values.shape[1]), device=device)
            bags[mode][start:start + len(batch)] = values

    lengths = torch.tensor(fragment_lengths, dtype=torch.float32, device=device)
    bags["lengths"] = (lengths - length_center) / length_scale
    bags["motifs"] = torch.from_numpy(np.concatenate(motif_codes)).to(device)
    return bags


def bag_features(bag, mode):
    if mode in mean.POOLING_MODES:
        return bag[mode]
    positions = 2 if mode == mean.BASELINES[0] else 4
    lengths = bag["lengths"]
    columns = bag["motifs"][:, :positions].long()
    columns += 1 + 256 * torch.arange(positions, device=lengths.device)
    features = lengths.new_zeros((len(lengths), 1 + 256 * positions))
    features[:, 0] = lengths
    return features.scatter_(1, columns, 1.0)


def file_signature(path):
    path = Path(path).resolve()
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


def bag_cache_path(args):
    if args.bag_cache is None:
        return None
    signature = (file_signature(args.checkpoint), file_signature(args.reference),
                 args.layer, args.fragments_per_sample, args.seed, args.batch_size,
                 *(file_signature(Path(__file__).with_name(name))
                   for name in ("gated_attn.py", "mean_pooling.py")),
                 *(file_signature(Path(__file__).resolve().parents[1] / "utils" / name)
                   for name in ("linear_probes.py", "models.py", "preprocess.py")))
    directory = args.bag_cache / blake2b(repr(signature).encode(), digest_size=16).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_atomic(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(data, stream)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def sum_gradients(parameters):
    """Sum task gradients through host memory, including zeros for idle workers."""
    flat = torch.cat([
        (parameter.grad if parameter.grad is not None else torch.zeros_like(parameter)).flatten()
        for parameter in parameters
    ]).cpu()
    dist.all_reduce(flat)
    flat = flat.to(parameters[0].device)
    for parameter, chunk in zip(parameters, flat.split([p.numel() for p in parameters])):
        parameter.grad = chunk.view_as(parameter)


def training_statistics(train, read_bag, dimensions, device, rank, world_size):
    """Compute fragment-wise moments from the training split only."""
    count = 0
    totals = [torch.zeros((2, dim), dtype=torch.float64, device=device) for dim in dimensions]
    for index in range(rank, len(train), world_size):
        bag = read_bag(train[index], f"normalization train {index + 1}/{len(train)}")
        count += len(bag["lengths"])
        for column, mode in enumerate(mean.MODES):
            values = bag_features(bag, mode).double()
            totals[column][0].add_(values.sum(dim=0))
            totals[column][1].add_(values.square().sum(dim=0))
        del bag, values
    packed = torch.cat([torch.tensor([count], dtype=torch.float64),
                        *(moment.flatten().cpu() for moment in totals)])
    if world_size > 1:
        dist.all_reduce(packed)
    count = packed[0]
    stats = {}
    for mode, moment in zip(mean.MODES, packed[1:].split([2 * dim for dim in dimensions])):
        total, squares = moment.reshape(2, -1)
        center = total / count
        std = (squares / count - center.square()).clamp_min(0).sqrt()
        scale = torch.where(std > 1e-6, std, 1.0)
        stats[mode] = (center.to(device=device, dtype=torch.float32),
                       scale.to(device=device, dtype=torch.float32))
    return stats


def balanced_draws(labels, rng):
    """Draw an epoch for each binary target, sharing repeated bag extraction."""
    multiplicities = np.zeros_like(labels)
    for index, target in enumerate(labels):
        eligible = np.flatnonzero(target >= 0)
        classes = target[eligible]
        probabilities = 0.5 / np.bincount(classes, minlength=2)[classes]
        draws = rng.choice(eligible, size=len(eligible), replace=True, p=probabilities)
        multiplicities[index] = np.bincount(draws, minlength=len(target))
    return multiplicities


def epoch_learning_rate(args, epoch):
    if epoch <= args.warmup_epochs and args.warmup_epochs > 1:
        fraction = (epoch - 1) / (args.warmup_epochs - 1)
        return args.min_learning_rate + fraction * (args.learning_rate - args.min_learning_rate)
    decay_start = max(1, args.warmup_epochs + args.plateau_epochs)
    if epoch <= decay_start:
        return args.learning_rate
    progress = (epoch - decay_start) / (args.epochs - decay_start)
    return args.min_learning_rate + 0.5 * (1 + cos(pi * progress)) * (
        args.learning_rate - args.min_learning_rate
    )


def normalize_bag(bag, mode, stats):
    center, scale = stats[mode]
    return (bag_features(bag, mode) - center) / scale


def train_epoch(train, read_bag, models, active, train_labels, stats, optimizer,
                rng, args, epoch, rank, world_size):
    models.train()
    counts = balanced_draws(train_labels, rng)
    order = rng.permutation(np.flatnonzero(counts[active.any(axis=1)].any(axis=0)))
    bags_per_step = args.bags_per_step or max(8, world_size)
    device_labels = torch.as_tensor(train_labels, device=next(models.parameters()).device)
    penalties = args.alpha / (train_labels >= 0).sum(axis=1)

    for start in range(0, len(order), bags_per_step):
        group = order[start:start + bags_per_step]
        group_counts = counts[:, group].sum(axis=1)
        participating = np.argwhere(active & (group_counts[:, None] > 0))
        optimizer.zero_grad(set_to_none=True)
        for offset in range(rank, len(group), world_size):
            index = group[offset]
            bag = read_bag(train[index], f"train epoch {epoch} {start + offset + 1}/{len(order)}")
            features = {}
            for target_index, column in participating:
                draws = counts[target_index, index]
                if draws == 0:
                    continue
                mode = mean.MODES[column]
                if mode not in features:
                    features[mode] = normalize_bag(bag, mode, stats)
                model = models[target_index][column]
                logits = model(features[mode])
                loss = F.cross_entropy(logits, device_labels[target_index, index])
                weights = model.classifier.weight
                penalty = (args.l1_ratio * weights.abs().sum()
                           + 0.5 * (1 - args.l1_ratio) * weights.square().sum())
                objective = loss + penalties[target_index] * penalty
                (objective * (draws / group_counts[target_index])).backward()
            del bag, features
        if world_size > 1:
            sum_gradients([p for target, column in participating
                           for p in models[target][column].parameters()])
        optimizer.step()


@torch.no_grad()
def validation_scores(validation, read_bag, models, active, val_labels, stats,
                      device, epoch, rank, world_size):
    models.eval()
    scores = torch.zeros((*active.shape, len(validation)), device=device)
    heads = np.argwhere(active)
    for index in range(rank, len(validation), world_size):
        included = val_labels[:, index] >= 0
        if not np.any(active[included]):
            continue
        bag = read_bag(validation[index], f"val epoch {epoch} {index + 1}/{len(validation)}")
        features = {}
        for target, column in heads:
            if included[target]:
                mode = mean.MODES[column]
                if mode not in features:
                    features[mode] = normalize_bag(bag, mode, stats)
                logits = models[target][column](features[mode])
                scores[target, column, index] = logits[1] - logits[0]
        del bag, features
    scores = scores.cpu()
    if world_size > 1:
        dist.reduce(scores, dst=0)
    return scores.numpy()


def validate_epoch(scores, active, val_labels, models, best, monitor, epoch, args):
    """Keep the highest-AUC checkpoint per head and early-stop on smoothed AUC."""
    improved = False
    for target, column in np.argwhere(active):
        key = int(target), int(column)
        eligible = val_labels[target] >= 0
        predictions = scores[target, column, eligible]
        if not np.isfinite(predictions).all():
            raise ValueError(f"Non-finite validation scores for classifier {key} at epoch {epoch}")
        auc = mean.binary_auc(val_labels[target, eligible] == 1, predictions)
        if key not in best or auc > best[key]["auc"]:
            best[key] = {
                "auc": float(auc), "epoch": epoch,
                "state_dict": {name: value.detach().cpu().clone()
                               for name, value in models[target][column].state_dict().items()},
                "scores": torch.from_numpy(predictions),
            }
            improved = True
        previous, peak, last_improved = monitor.get(key, (auc, -np.inf, epoch))
        smoothed = previous + (auc - previous) / 3
        if smoothed > peak + args.min_auc_improvement:
            peak, last_improved = smoothed, epoch
        monitor[key] = smoothed, peak, last_improved
        if epoch - last_improved >= args.patience:
            active[key] = False
    return improved


def run_training(args, splits, labels, targets, device, rank, world_size):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    encoder, config, autosomes_only = mean.load_frozen_encoder(args, device)
    hidden_size = encoder.config.hidden_size
    dimensions = (3 * hidden_size, 8 * hidden_size, 1 + 2 * 256, 1 + 4 * 256)
    models = nn.ModuleList([
        nn.ModuleList([GatedAttentionMIL(dim, args.attention_dim, args.projection_dim)
                       for dim in dimensions])
        for _ in targets
    ]).to(device)
    optimizer = torch.optim.Adam(models.parameters(), lr=args.learning_rate)
    train, validation = splits["train"], splits["val"]
    train_labels = np.stack([labels[target]["train"] for target in targets])
    val_labels = np.stack([labels[target]["val"] for target in targets])
    cache_dir = bag_cache_path(args)
    active = np.ones((len(targets), len(mean.MODES)), dtype=bool)
    best, monitor = {}, {}
    output = args.output
    if rank == 0 and output is None:
        run_id = os.environ.get("SLURM_JOB_ID") or uuid4().hex[:12]
        output = Path(f"gated-attn-{run_id}.pt")

    genome = mean.Genome(args.reference)
    try:
        cache = mean.ReferenceCache(genome, config.reference_cache_bp)

        def read_bag(sample, progress):
            path = None
            if cache_dir is not None:
                key = blake2b(repr(file_signature(sample.path)).encode(), digest_size=16)
                path = cache_dir / f"{key.hexdigest()}.pt"
                if path.is_file():
                    return torch.load(path, map_location=device, weights_only=True)
            fragments = mean.sample_fragments(sample.path, cache, config,
                                             args.fragments_per_sample, args.seed, autosomes_only)
            if not fragments:
                raise ValueError(f"No eligible fragments in {sample.path}")
            print(f"rank {rank} {progress}  {sample.path.name}  {len(fragments):,} fragments",
                  flush=True)
            bag = extract_bag(fragments, encoder, config, args.batch_size, args.layer, device)
            if path is not None:
                save_atomic({key: value.cpu() for key, value in bag.items()}, path)
            return bag

        if rank == 0:
            print(f"Computing normalization from {len(train):,} training bags", flush=True)
        stats = training_statistics(train, read_bag, dimensions, device, rank, world_size)
        for epoch in range(1, args.epochs + 1):
            lr = epoch_learning_rate(args, epoch)
            optimizer.param_groups[0]["lr"] = lr
            if rank == 0:
                print(f"Training epoch {epoch}  learning rate {lr:.3g}  "
                      f"{active.sum()} active heads", flush=True)
            train_epoch(train, read_bag, models, active, train_labels, stats, optimizer,
                        rng, args, epoch, rank, world_size)
            scores = validation_scores(validation, read_bag, models, active, val_labels, stats,
                                       device, epoch, rank, world_size)
            if rank == 0:
                improved = validate_epoch(scores, active, val_labels, models, best, monitor,
                                          epoch, args)
                if improved:
                    save_atomic({
                        "models": {(targets[target], mean.MODES[column]): result
                                   for (target, column), result in best.items()},
                        "normalization": {mode: (center.cpu(), scale.cpu())
                                          for mode, (center, scale) in stats.items()},
                        "dimensions": dict(zip(mean.MODES, dimensions)),
                        "args": {key: str(value) if isinstance(value, Path) else value
                                 for key, value in vars(args).items()},
                    }, output)
                print(f"Epoch {epoch} validation finished  best checkpoints {output}", flush=True)
            if world_size > 1:
                dist.broadcast(torch.from_numpy(active.view(np.uint8)), src=0)
            if not active.any():
                break
    finally:
        genome.close()

    if rank == 0:
        for column, mode in enumerate(mean.MODES):
            print(f"\nGated attention  {mode}  (best validation epoch per classifier)")
            mean.report(labels, {target: best[index, column]["scores"].numpy()
                                 for index, target in enumerate(targets)})


def main():
    args = parse_args()
    splits = mean.load_samples(args.metadata, args.fragments_dir)
    labels = mean.task_labels(splits, mean.TASK_SELECTION[args.task])
    targets = mean.evaluable_targets(labels)
    device, rank, world_size = mean.setup_workers(args.device, backend="gloo")
    try:
        if targets:
            run_training(args, splits, labels, targets, device, rank, world_size)
        elif rank == 0:
            mean.report(labels, {})
    finally:
        if world_size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
