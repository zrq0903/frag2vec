#!/usr/bin/env python3
"""Plot held-out single-nucleotide masking accuracy inside and outside fragment ends.

Motif baselines use ten bases or three bases on each side.
The target alone is hidden.
Unseen motifs fall back to the most frequent training base.
The global baseline guesses from the four training base frequencies and
is scored by its expected accuracy. Intervals bootstrap validation samples.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from linear_probes import DEFAULT_CHECKPOINT, load_encoder, make_dataset
from models import CUT, MASK, PAD, T, restore_masked_bases
from preprocess import collate_fragments
from train_base import load_metadata_paths


SHARED_DATA = Path("/dcai/projects/iu_0082/shared_data")
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "output/fragment_mlm_2/per_base_accuracy_single_mask.png"
END_BP = 50
END_OFFSETS = np.r_[np.arange(-END_BP, 0), np.arange(1, END_BP + 1)]
END_BINS = 2 * len(END_OFFSETS)
END_MODELS = ("MLM", "±3 bp motif")
OVERALL_START = len(END_MODELS) * END_BINS
MOTIF_RADII = (10, 3)
CONTEXTS = tuple(tuple(range(-radius, 0)) + tuple(range(1, radius + 1))
                 for radius in MOTIF_RADII)
SHORT_CONTEXT = CONTEXTS[1]
SHORT_CONTEXT_COUNT = (PAD + 1) ** len(SHORT_CONTEXT)
OVERALL_MODELS = ("MLM", "±10 bp motif", "±3 bp motif", "Global base frequencies")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                        help="Trusted local MLM checkpoint")
    parser.add_argument("--reference", type=Path, default=SHARED_DATA / "references/hg38.2bit")
    parser.add_argument("--metadata", type=Path,
                        default=SHARED_DATA / "finaleDB/finaledb_real_metadata.csv")
    parser.add_argument("--fragments-dir", type=Path)
    parser.add_argument("--train-count", type=int, default=200000, help="Fragments for fitting the baselines")
    parser.add_argument("--val-count", type=int, default=50000, help="Fragments for scoring all methods")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=1_000, help="Validation sample bootstrap replicates")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if min(args.train_count, args.val_count, args.batch_size) < 1 or args.num_workers < 0:
        parser.error("Fragment counts and batch size must be positive, and workers must be nonnegative")
    if args.bootstrap < 2:
        parser.error("--bootstrap must be at least 2")
    return args


def make_loader(dataset, args):
    workers = min(args.num_workers, len(dataset.paths), dataset.fragments_per_epoch)
    # Recreate both single-process and worker RNG streams when replaying validation.
    dataset.set_epoch(0)
    generator = torch.Generator().manual_seed(args.seed)
    return DataLoader(dataset, batch_size=args.batch_size, num_workers=workers,
                      collate_fn=collate_fragments, generator=generator)


def motif_contexts(ids, rows, cols, contexts=CONTEXTS):
    """Read context from the unmasked sequence, skipping CUT and the target."""
    dna = ids <= T
    ranks = np.cumsum(dna, axis=1) - 1
    dna_rows, dna_cols = np.nonzero(dna)
    padding = max(MOTIF_RADII)
    flanked = np.full((len(ids), ids.shape[1] + 2 * padding), PAD, dtype=np.uint8)
    flanked[dna_rows, ranks[dna_rows, dna_cols] + padding] = ids[dna_rows, dna_cols]
    centers = ranks[rows, cols] + padding
    keys = []
    for offsets in contexts:
        key = np.zeros(len(rows), dtype=np.int64)
        for offset in offsets:
            key = (PAD + 1) * key + flanked[rows, centers + offset]
        keys.append(key)
    return keys


def sample_overall_targets(seq, rng):
    dna = seq <= T
    lengths = dna.sum(axis=1)
    rows = np.arange(len(seq))
    cols = np.nonzero(dna)[1][np.cumsum(lengths) - lengths + rng.integers(lengths)]
    return rows, cols


def collect_validation_contexts(loader, seed):
    rng = np.random.default_rng(seed)
    long_keys = []
    for batch in loader:
        seq = restore_masked_bases(batch["input_ids"], batch["labels"]).numpy()
        rows, cols = sample_overall_targets(seq, rng)
        (keys,) = motif_contexts(seq, rows, cols, CONTEXTS[:1])
        long_keys.append(keys)
    if not long_keys:
        raise ValueError("No validation fragments for scoring baselines")
    # The short table is small enough to fit every key needed by the end profiles.
    return np.unique(np.concatenate(long_keys)), np.arange(SHORT_CONTEXT_COUNT)


def fit_baselines(loader, validation_contexts):
    base_counts = np.zeros(4, dtype=np.int64)
    motif_counts = [np.zeros((len(contexts), 4), dtype=np.int64)
                    for contexts in validation_contexts]
    for batch in loader:
        ids = restore_masked_bases(batch["input_ids"], batch["labels"]).numpy()
        rows, cols = np.nonzero(ids <= T)
        truth = ids[rows, cols]
        keys = motif_contexts(ids, rows, cols)
        base_counts += np.bincount(truth, minlength=4)
        for contexts, counts, key in zip(validation_contexts, motif_counts, keys):
            indices = np.searchsorted(contexts, key).clip(max=len(contexts) - 1)
            matches = contexts[indices] == key
            np.add.at(counts, (indices[matches], truth[matches]), 1)
    if not base_counts.sum():
        raise ValueError("No training bases for fitting baselines")
    guesses = []
    for contexts, counts in zip(validation_contexts, motif_counts):
        seen = counts.any(axis=1)
        guesses.append(dict(zip(contexts[seen], counts[seen].argmax(axis=1))))
    return base_counts / base_counts.sum(), guesses


def single_mask_correct(encoder, ids, attention, rows, cols, batch_size):
    rows = torch.as_tensor(rows, device=ids.device)
    cols = torch.as_tensor(cols, device=ids.device)
    matches = []
    for batch_rows, batch_cols in zip(rows.split(batch_size), cols.split(batch_size)):
        masked = ids.index_select(0, batch_rows)
        row_index = torch.arange(len(batch_rows), device=ids.device)
        truth = masked[row_index, batch_cols]
        masked[row_index, batch_cols] = MASK
        logits = encoder(masked, attention.index_select(0, batch_rows))["logits"]
        matches.append(logits[row_index, batch_cols].argmax(dim=-1) == truth)
    return torch.cat(matches).cpu().numpy()


def fragment_end_targets(seq):
    cuts = seq == CUT
    left = cuts.argmax(axis=1)[:, None]
    right = (seq.shape[1] - 1 - cuts[:, ::-1].argmax(axis=1))[:, None]
    left_cols = left + END_OFFSETS
    right_cols = right - END_OFFSETS
    cols = np.column_stack((left_cols, right_cols))
    within_end = np.column_stack((left_cols < right, right_cols > left))
    within_sequence = (cols >= 0) & (cols < seq.shape[1])
    is_base = np.take_along_axis(seq, cols.clip(0, seq.shape[1] - 1), axis=1) <= T
    rows, bins = np.nonzero(within_end & within_sequence & is_base)
    return rows, bins, cols[rows, bins]


@torch.inference_mode()
def evaluate(loader, encoder, device, frequencies, motif_guesses, *, seed, batch_size):
    # Each sample contributes successes and trials for both end profiles and all methods.
    totals = {}
    width = OVERALL_START + len(OVERALL_MODELS)
    rng = np.random.default_rng(seed)
    majority = frequencies.argmax()
    short_guesses = np.full(SHORT_CONTEXT_COUNT, majority, dtype=np.uint8)
    for context, guess in motif_guesses[1].items():
        short_guesses[context] = guess
    for batch in loader:
        ids = restore_masked_bases(batch["input_ids"], batch["labels"])
        seq = ids.numpy()
        rows, cols = sample_overall_targets(seq, rng)
        truth = seq[rows, cols]
        keys = motif_contexts(seq, rows, cols)

        end_rows, bins, end_cols = fragment_end_targets(seq)
        (end_keys,) = motif_contexts(seq, end_rows, end_cols, (SHORT_CONTEXT,))
        end_motif_correct = short_guesses[end_keys] == seq[end_rows, end_cols]
        correct = single_mask_correct(
            encoder, ids.to(device), batch["attention_mask"].to(device),
            np.concatenate((rows, end_rows)), np.concatenate((cols, end_cols)),
            batch_size,
        )
        overall_correct, end_correct = np.split(correct, [len(rows)])
        sample_ids, sample_indices = np.unique(batch["sample_id"], return_inverse=True)
        values = np.zeros((len(sample_ids), 2, width))
        values[:, 1, OVERALL_START:] = np.bincount(sample_indices, minlength=len(sample_ids))[:, None]
        motif_correct = [
            np.fromiter((guess.get(context, majority) for context in key),
                        dtype=np.int64, count=len(key)) == truth
            for guess, key in zip(motif_guesses, keys)
        ]
        scores = [overall_correct, *motif_correct, frequencies[truth]]
        for i, score in enumerate(scores, OVERALL_START):
            values[:, 0, i] = np.bincount(sample_indices, weights=score, minlength=len(sample_ids))
        end_groups = sample_indices[end_rows]
        np.add.at(values[:, 0], (end_groups, bins), end_correct)
        np.add.at(values[:, 0], (end_groups, END_BINS + bins), end_motif_correct)
        np.add.at(values[:, 1], (end_groups, bins), 1)
        values[:, 1, END_BINS:OVERALL_START] = values[:, 1, :END_BINS]

        for sample, value in zip(sample_ids, values):
            if sample in totals:
                totals[sample] += value
            else:
                totals[sample] = value.copy()
    if len(totals) < 2:
        raise ValueError("At least two held-out samples are required for confidence intervals")
    return np.stack(list(totals.values()))


def summarize(totals, replicates, seed):
    def divide(successes, trials):
        return np.divide(successes, trials, where=trials > 0,
                         out=np.full(trials.shape, np.nan))

    hits, trials = totals.sum(axis=0)
    n = len(totals)
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=replicates)
    draws = divide(weights @ totals[:, 0], weights @ totals[:, 1])
    lower = np.full(trials.shape, np.nan)
    upper = np.full(trials.shape, np.nan)
    observed = np.isfinite(draws).any(axis=0)
    lower[observed], upper[observed] = np.nanquantile(draws[:, observed], (0.025, 0.975), axis=0)
    return divide(hits, trials), lower, upper, trials


def plot_results(accuracy, lower, upper, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), layout="constrained")
    distance = np.insert(END_OFFSETS, END_BP, 0)
    colors = ("#126782", "#ba4a28")
    for model, (ends, name) in enumerate(zip(axes[:2], END_MODELS)):
        for side, (label, color) in enumerate(zip(("Left end", "Right end"), colors)):
            start = model * END_BINS + side * len(END_OFFSETS)
            region = slice(start, start + len(END_OFFSETS))
            line, low, high = (np.insert(values[region], END_BP, np.nan)
                               for values in (accuracy, lower, upper))
            ends.plot(distance, line, marker=".", color=color, label=label)
            ends.fill_between(distance, low, high, color=color, alpha=0.18)
        ends.axvline(0, color="#888888", linewidth=1, linestyle=":")
        ends.set(xlabel="Distance from cut (bp) · negative = flank, positive = inside",
                 ylabel="Masked-base accuracy", title=f"{name} accuracy near fragment ends",
                 xticks=np.arange(-END_BP, END_BP + 1, 10))
        ends.yaxis.set_major_formatter(PercentFormatter(1))
        ends.legend(frameon=False)

    overall = axes[-1]
    region = slice(OVERALL_START, None)
    bars = np.arange(len(OVERALL_MODELS))
    overall.barh(bars, accuracy[region], color=[colors[0], "#819aa5", "#819aa5", "#819aa5"])
    overall.hlines(bars, lower[region], upper[region], color="#202020")
    overall.set(yticks=bars, yticklabels=OVERALL_MODELS, xlim=(0, 1), xlabel="Masked-base accuracy",
                title="Overall accuracy, including flanks")
    overall.invert_yaxis()
    overall.xaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle("One masked nucleotide per input · 95% sample-bootstrap intervals")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    device = torch.device(device_name)
    encoder, config, saved_args = load_encoder(args.checkpoint, -1, device)
    train_paths, val_paths = load_metadata_paths(args.metadata, args.fragments_dir)
    train = make_dataset(train_paths, args.reference, config, saved_args,
                         count=args.train_count, seed=args.seed, index_open_errors_only=True)
    validation = make_dataset(val_paths, args.reference, config, saved_args,
                              count=args.val_count, seed=args.seed + 1, index_open_errors_only=True)
    train_samples = {Path(p).name.split(".")[0] for p in train.paths}
    val_samples = {Path(p).name.split(".")[0] for p in validation.paths}
    if train_samples & val_samples or {Path(p).resolve() for p in train.paths} & {
        Path(p).resolve() for p in validation.paths
    }:
        raise SystemExit("Training and validation fragment files must come from disjoint samples")

    validation_seed = args.seed + 1
    print(f"Collecting motif contexts from {args.val_count:,} held-out fragments", flush=True)
    validation_contexts = collect_validation_contexts(make_loader(validation, args), validation_seed)
    print(f"Fitting baselines on {args.train_count:,} fragments", flush=True)
    frequencies, motif_guesses = fit_baselines(make_loader(train, args), validation_contexts)
    print(f"Evaluating {args.val_count:,} held-out fragments on {device}", flush=True)
    totals = evaluate(make_loader(validation, args), encoder, device, frequencies, motif_guesses,
                      seed=validation_seed, batch_size=args.batch_size)
    accuracy, lower, upper, trials = summarize(totals, args.bootstrap, args.seed)
    end_trials = trials[:END_BINS].reshape(2, len(END_OFFSETS))
    print(f"Evaluated {end_trials[:, END_BP:].sum():,.0f} inside-end targets, "
          f"{end_trials[:, :END_BP].sum():,.0f} flank-side targets, and "
          f"{trials[OVERALL_START]:,.0f} randomly sampled overall targets "
          f"across {len(totals):,} held-out samples.")
    for i, model in enumerate(OVERALL_MODELS, OVERALL_START):
        print(f"{model:<24} {accuracy[i]:.2%} (95% CI {lower[i]:.2%} to {upper[i]:.2%})")
    plot_results(accuracy, lower, upper, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
