#!/usr/bin/env python3
"""Evaluate mean-pooled fragment embeddings and 4-mer baselines.

Use FinaleDB's base_model_split (train/val) to fit and evaluate sample-level
elastic-net classifiers for cancers vs healthy (task A), each cancer type vs
healthy (task B), and each cancer type vs other cancers (task C).
Samples with fewer than the requested number of eligible fragments use all
eligible rows.

Example:
    python frag2vec/MIL/mean_pooling.py --metadata /path/to/finaledb_real_metadata.csv \
        --reference /path/to/hg38.2bit --device cuda
"""

from __future__ import annotations

import argparse
import csv
import gzip
import heapq
from dataclasses import dataclass
from hashlib import blake2b
from itertools import islice
import os
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
import torch
from torch import distributed as dist
from torch.nn.utils.rnn import pad_sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
from linear_probes import DEFAULT_CHECKPOINT, load_encoder
from preprocess import PAD, Genome, ReferenceCache, encode_fragment_window

POOLING_MODES = ("cuts_body_concat", "window_concat")
BASELINES = ("length_end_motifs", "length_end_and_flank_motifs")
MODES = (*POOLING_MODES, *BASELINES)
TASK_SELECTION = {"a": ("a",), "b": ("b",), "c": ("c",),
                  "both": ("a", "b"), "all": ("a", "b", "c")}
TASK_NAMES = {"a": "Pan-cancer detection", "b": "Each cancer type vs healthy",
              "c": "Each cancer type vs all other cancers"}
NONMALIGNANT_DISEASE_TYPES = {
    "hepatitis b", "cirrhosis", "liver transplant",
    "inflammatory bowel disease", "systemic lupus erythematosus",
}
KMER_WEIGHTS = np.array([64, 16, 4, 1])


@dataclass(frozen=True)
class Sample:
    path: Path
    kind: str


def add_common_args(parser):
    parser.add_argument("--metadata", type=Path, required=True, help="FinaleDB metadata CSV")
    parser.add_argument("--fragments-dir", type=Path, help="Defaults to fragments/ next to the CSV")
    parser.add_argument("--reference", required=True, help="Indexed hg38 FASTA or hg38.2bit")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                        help="Trusted local MLM checkpoint")
    parser.add_argument("--layer", type=int, default=-1, help="Encoder layer (-1 for last)")
    parser.add_argument("--fragments-per-sample", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--task", choices=TASK_SELECTION, default="all",
                        help="A: cancer vs healthy, B: each type vs healthy, "
                             "C: each type vs other cancers, both: A and B")
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="Elastic-net penalty strength on the classifier coefficients")
    parser.add_argument("--l1-ratio", type=float, default=0.5,
                        help="L1 fraction of the elastic-net penalty")


def validate_common_args(parser, args):
    if min(args.fragments_per_sample, args.batch_size) < 1 or args.seed < 0:
        parser.error("Fragment count and batch size must be positive, and seed must be nonnegative")
    if not np.isfinite(args.alpha) or args.alpha <= 0 or not 0 <= args.l1_ratio <= 1:
        parser.error("--alpha must be finite and positive, and --l1-ratio must be between 0 and 1")


def load_samples(metadata, fragments_dir):
    directory = fragments_dir if fragments_dir is not None else metadata.parent / "fragments"
    splits = {"train": [], "val": []}
    patients = {"train": set(), "val": set()}
    paths = set()
    missing = 0
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"base_model_split", "hg38_frag_filename", "type", "study", "patient_id"}
        if absent := required.difference(reader.fieldnames or ()):
            raise ValueError(f"Metadata CSV is missing columns: {', '.join(sorted(absent))}")
        for row in reader:
            split = (row["base_model_split"] or "").strip()
            if split in {"", "test", "exclude"}:
                continue
            if split not in splits:
                raise ValueError(f"Unknown base_model_split {split!r} on CSV line {reader.line_num}")
            kind = (row["type"] or "").strip().casefold()
            if not kind:
                raise ValueError(f"Missing type on CSV line {reader.line_num}")
            if kind in NONMALIGNANT_DISEASE_TYPES:
                continue
            filename = (row["hg38_frag_filename"] or "").strip()
            patient = (row["patient_id"] or "").strip()
            if not (filename and patient):
                raise ValueError(f"Missing filename or patient_id on CSV line {reader.line_num}")
            path = directory / filename
            if not path.is_file():
                missing += 1
                continue
            resolved = path.resolve()
            if resolved in paths:
                raise ValueError(f"Fragment file occurs more than once: {path}")
            paths.add(resolved)
            patients[split].add(((row["study"] or "").strip(), patient))
            splits[split].append(Sample(path, kind))
    if missing:
        print(f"Skipping {missing:,} unavailable fragment files under {directory}", file=sys.stderr)
    if patients["train"] & patients["val"]:
        raise ValueError("Training and validation must use disjoint patients within each study")
    return splits


def task_labels(splits, tasks):
    """Build binary targets in specimen order, using -1 for excluded samples."""
    kinds = {split: np.array([sample.kind for sample in samples], dtype=str)
             for split, samples in splits.items()}
    labels = {}
    if "a" in tasks:
        labels["a", "cancer"] = {split: (values != "healthy").astype(np.int64)
                                 for split, values in kinds.items()}
        for split, values in labels["a", "cancer"].items():
            if not 0 < values.sum() < len(values):
                raise ValueError(f"Task A {split} split must include cancer and healthy samples")
    cancer_types = sorted({str(kind) for values in kinds.values() for kind in values}
                          - {"healthy"})
    for task in ("b", "c"):
        if task not in tasks:
            continue
        if not cancer_types:
            raise ValueError(f"Task {task.upper()} requires at least one cancer type")
        for kind in cancer_types:
            labels[task, kind] = {
                split: np.where(values == kind, 1, np.where(
                    (values == "healthy") if task == "b" else (values != "healthy"), 0, -1
                ))
                for split, values in kinds.items()
            }
    return labels


def evaluable_targets(labels):
    """ROC AUC and binary fitting require both classes in their respective splits."""
    return [target for target, splits in labels.items()
            if all(np.any(values == 0) and np.any(values == 1) for values in splits.values())]


def sample_fragments(path, cache, config, count, seed, autosomes_only):
    """Keep the count smallest random priorities among eligible rows."""
    # Seed by filename so changing the cohort or its ordering preserves the sample.
    digest = blake2b(path.name.encode(), digest_size=8).digest()
    rng = np.random.default_rng([seed, int.from_bytes(digest, "little")])
    autosomes = {name for i in range(1, 23) for name in (str(i), f"chr{i}")}
    reservoir = []
    cutoff = 1.0
    opener = gzip.open if path.suffix in {".gz", ".bgz"} else open
    with opener(path, "rt") as stream:
        row_offset = 0
        while lines := list(islice(stream, 16_384)):
            priorities = rng.random(len(lines))
            for index in np.flatnonzero(priorities < cutoff):
                priority = priorities[index]
                if priority >= cutoff:
                    continue
                fields = lines[index].split()
                if len(fields) < 3:
                    continue
                chrom = fields[0]
                if autosomes_only and chrom not in autosomes:
                    continue
                try:
                    start, end = int(fields[1]), int(fields[2])
                    if config.min_mapq is not None and (
                        len(fields) < 4 or int(fields[3]) < config.min_mapq
                    ):
                        continue
                except ValueError:
                    continue
                length = end - start
                if not config.min_length <= length <= config.max_length:
                    continue
                left, right = start - config.flank, end + config.flank
                size = cache.genome.sizes.get(chrom)
                if size is None or left < 0 or right > size:
                    continue
                window = cache.fetch(chrom, left, right)
                try:
                    ids = encode_fragment_window(window, length, config.flank)
                except (ValueError, UnicodeEncodeError):
                    continue
                entry = (-priority, row_offset + int(index), ids, length)
                if len(reservoir) < count:
                    heapq.heappush(reservoir, entry)
                else:
                    heapq.heapreplace(reservoir, entry)
                if len(reservoir) == count:
                    cutoff = -reservoir[0][0]
            row_offset += len(lines)
    return [(ids, length) for _, _, ids, length in sorted(reservoir, key=lambda item: item[1])]


def fragment_motif_codes(fragments, flank):
    """Return left/right end and flank 4-mer IDs in that order."""
    left_cut = flank + 1
    motifs = []
    for ids, length in fragments:
        right_cut = left_cut + 1 + length
        # Read each end inward, reverse-complementing both right-cut motifs.
        motifs.append((
            ids[left_cut + 1:left_cut + 5],
            3 - ids[right_cut - 4:right_cut][::-1],
            ids[left_cut - 4:left_cut],
            3 - ids[right_cut + 1:right_cut + 5][::-1],
        ))
    return np.asarray(motifs) @ KMER_WEIGHTS


@torch.inference_mode()
def pool_sample(fragments, encoder, flank, batch_size, layer, device):
    """Average fragment embeddings, length and position-specific motif one-hots."""
    sums = {}
    motif_counts = np.zeros((4, 256), dtype=np.int64)
    length_sum = 0
    for start in range(0, len(fragments), batch_size):
        batch = fragments[start:start + batch_size]
        length_sum += sum(length for _, length in batch)
        tokens = [torch.from_numpy(ids) for ids, _ in batch]
        codes = fragment_motif_codes(batch, flank)
        for position, column in enumerate(codes.T):
            motif_counts[position] += np.bincount(column, minlength=256)

        inputs = pad_sequence(tokens, batch_first=True, padding_value=PAD).to(
            device=device, dtype=torch.long
        )
        embeddings = encoder.extract_embeddings_by_pooling(
            inputs, inputs.ne(PAD), layer=layer, pooling_modes=POOLING_MODES
        )
        for mode, values in embeddings.items():
            batch_sum = values.sum(dim=0, dtype=torch.float64)
            if mode in sums:
                sums[mode].add_(batch_sum)
            else:
                sums[mode] = batch_sum

    count = len(fragments)
    # Move only the final sums to the host for the Gloo gather and CPU fitting.
    pooled = {mode: values.cpu().numpy() / count for mode, values in sums.items()}
    for name, positions in zip(BASELINES, (2, 4)):
        pooled[name] = np.r_[length_sum, motif_counts[:positions].ravel()] / count
    return pooled


class ClassifierFitError(RuntimeError):
    """A classifier fit did not produce a converged solution."""


def predict(train, labels, validation, alpha, l1_ratio):
    """Fit binary elastic-net logistic regression and return positive-class logits."""
    center = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale == 0] = 1
    x = (train - center) / scale
    n = len(labels)
    size = x.shape[1]
    sign = 1 - 2 * labels
    l1_strength = alpha * l1_ratio
    # The binary logit is the difference between the former two class logits.
    # Symmetric class coefficients (+/- half the difference) preserve the L1
    # penalty and halve the sum of squares for the same logit difference.
    l2_strength = alpha * (1 - l1_ratio) / 2

    def objective(parameters):
        # Represent each coefficient by the difference of two nonnegative
        # variables. Their sum yields the L1 penalty at the optimum.
        positive, negative = parameters[:size], parameters[size:2 * size]
        weights = positive - negative
        margin = sign * (x @ weights + parameters[-1])
        loss = (np.logaddexp(0, margin).sum()
                + l1_strength * (positive.sum() + negative.sum())
                + 0.5 * l2_strength * np.square(weights).sum())
        residual = sign * expit(margin)
        gradient = x.T @ residual + l2_strength * weights
        return loss / n, np.r_[gradient + l1_strength, -gradient + l1_strength,
                               residual.sum(axis=0)] / n

    initial = np.zeros(2 * size + 1)
    cases = labels.sum()
    initial[-1] = np.log(cases / (n - cases))
    result = minimize(
        objective, initial, method="L-BFGS-B", jac=True,
        bounds=[(0, None)] * (2 * size) + [(None, None)],
        options={"maxiter": 10_000, "maxfun": 25_000, "maxcor": 20, "ftol": 1e-10},
    )
    if not result.success or not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise ClassifierFitError(f"{result.message} after {result.nit:,} iterations")
    weights = result.x[:size] - result.x[size:2 * size]
    return ((validation - center) / scale) @ weights + result.x[-1]


def binary_auc(labels, scores):
    """Compute ROC AUC with ties assigned their average rank."""
    positive = int(labels.sum())
    negative = len(labels) - positive
    ranks = rankdata(scores)
    return (ranks[labels].sum() - positive * (positive + 1) / 2) / (positive * negative)


def report(labels, scores, *, failed_targets=()):
    cancer_detection = ("a", "cancer")
    if cancer_detection in labels:
        cases = labels[cancer_detection]["val"] == 1
        auc = (f"{binary_auc(cases, scores[cancer_detection]):.4f}"
               if cancer_detection in scores else "N/A (fit failed)")
        print(f"Task A  Cancer vs healthy  ROC AUC {auc}  "
              f"({cases.sum()} cancer, {(~cases).sum()} healthy)")

    for task in ("b", "c"):
        targets = [target for target in labels if target[0] == task]
        if not targets:
            continue
        print(f"Task {task.upper()}  {TASK_NAMES[task]}")
        print(f"{'Cancer type':<18} {'Cases':>6} {'Controls':>8} {'ROC AUC':>12}")
        for target in targets:
            values = labels[target]["val"]
            cases, controls = values == 1, values == 0
            if target in scores:
                auc = f"{binary_auc(cases[values >= 0], scores[target]):.4f}"
            else:
                auc = "Fit failed" if target in failed_targets else "N/A"
            print(f"{target[1].title():<18} {cases.sum():>6} {controls.sum():>8} {auc:>12}")
        if any(target not in scores and target not in failed_targets for target in targets):
            print("N/A indicates that training or validation lacks one of the two classes.")


def setup_workers(device_name, *, backend=None):
    """Select one device and join the process group when launched with multiple workers."""
    slurm_workers = os.environ.get("MIL_SLURM_WORKERS")
    if slurm_workers:
        world_size = int(slurm_workers)
        rank = int(os.environ["SLURM_PROCID"])
        local_rank = int(os.environ["SLURM_LOCALID"])
    else:
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA requested but unavailable")
        # Slurm GPU binding can expose only the GPU assigned to this worker.
        device_index = 0 if slurm_workers and torch.cuda.device_count() == 1 else local_rank
        device = torch.device("cuda", device_index)
        torch.cuda.set_device(device)
    if world_size > 1:
        backend = backend or ("nccl" if device.type == "cuda" else "gloo")
        dist.init_process_group(backend, rank=rank, world_size=world_size)
    return device, rank, world_size


def load_frozen_encoder(args, device):
    encoder, config, saved_args = load_encoder(args.checkpoint, args.layer, device)
    if config.flank < 4 or config.min_length < 4:
        raise SystemExit("The experiment requires at least 4 nt in the flanks and fragment body")
    autosomes_only = (
        saved_args.get("sampler", "indexed") == "indexed"
        and not saved_args.get("include_sex_chromosomes", False)
    )
    return encoder, config, autosomes_only


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    add_common_args(parser)
    args = parser.parse_args()
    validate_common_args(parser, args)
    splits = load_samples(args.metadata, args.fragments_dir)
    labels = task_labels(splits, TASK_SELECTION[args.task])
    targets = evaluable_targets(labels)
    # Pooled features are NumPy arrays. Gather them on the CPU to avoid
    # NCCL device discovery under Slurm's per-task GPU binding.
    device, rank, world_size = setup_workers(args.device, backend="gloo")
    try:
        if not targets:
            if rank == 0:
                report(labels, {})
            return
        encoder, config, autosomes_only = load_frozen_encoder(args, device)
        features = {split: {} for split in splits}

        genome = Genome(args.reference)
        try:
            cache = ReferenceCache(genome, config.reference_cache_bp)
            for split, samples in splits.items():
                for index in range(rank, len(samples), world_size):
                    sample = samples[index]
                    fragments = sample_fragments(sample.path, cache, config,
                                                 args.fragments_per_sample, args.seed, autosomes_only)
                    if not fragments:
                        raise ValueError(f"No eligible fragments in {sample.path}")
                    print(f"rank {rank} {split} {index + 1}/{len(samples)}  {sample.path.name}  "
                          f"{len(fragments):,} fragments", flush=True)
                    features[split][index] = pool_sample(
                        fragments, encoder, config.flank, args.batch_size, args.layer, device
                    )
                    del fragments
        finally:
            genome.close()

        if world_size > 1:
            shards = [None] * world_size if rank == 0 else None
            dist.gather_object(features, shards)
    finally:
        if world_size > 1:
            dist.destroy_process_group()

    if world_size > 1:
        if rank != 0:
            return
        for shard in shards[1:]:
            for split in splits:
                features[split].update(shard[split])

    for mode in MODES:
        train = np.stack([features["train"][index][mode] for index in range(len(splits["train"]))])
        validation = np.stack([features["val"][index][mode] for index in range(len(splits["val"]))])
        print(f"\n{mode}", flush=True)
        scores = {}
        failed_targets = set()
        for target in targets:
            y_train, y_val = labels[target]["train"], labels[target]["val"]
            keep_train, keep_val = y_train >= 0, y_val >= 0
            try:
                scores[target] = predict(train[keep_train], y_train[keep_train], validation[keep_val],
                                         args.alpha, args.l1_ratio)
            except ClassifierFitError as error:
                failed_targets.add(target)
                task, kind = target
                print(f"{mode}: Task {task.upper()} ({kind}) elastic-net fit failed: {error}",
                      file=sys.stderr, flush=True)
        report(labels, scores, failed_targets=failed_targets)


if __name__ == "__main__":
    main()
