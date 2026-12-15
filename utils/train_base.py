#!/usr/bin/env python3
"""Train the encoder-only cfDNA fragment MLM in models.py.

Requires models.py and preprocess.py in the same directory.

Example (recommended Tabix-indexed sampler)::

    python train_base.py \
      --reference /path/to/hg38.2bit \
      --metadata /path/to/finaledb_real_metadata.csv \
      --sampler indexed --fragments-per-epoch 200000 \
      --batch-size 64 --num-workers 4 --epochs 10 \
      --output-dir runs/fragment_mlm

The CSV's ``base_model_split`` column selects training and validation files.
By default, fragment files are read from the ``fragments`` directory next to
the CSV. You can also pass file paths or globs directly::

    ... --frags '/path/to/train/*.frag.gz' \
        --val-frags '/path/to/val/*.frag.gz' --val-fragments 10000

The indexed sampler defines an epoch as a fixed number of *draws* and samples
genomic windows before choosing fragments. Validation replays the same fragment
draws, orientations, and masks at every epoch with the same inputs and settings.
With torchrun, each rank gets a separate shard of the indexed training files.
The fragment budget is shared across ranks, and batch size is per rank.

Checkpoints are saved as last.pt after each epoch, and best.pt if validation
is configured. With Matplotlib installed, loss.png is updated after each epoch.
Checkpoints include the loss history so the curve can continue after resuming.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
from dataclasses import asdict
from glob import escape as escape_glob
from importlib.util import find_spec
from itertools import islice
import math
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from models import FragmentMLM, FragmentModelConfig, IGNORE_INDEX
from preprocess import (
    Config as PreprocessConfig,
    FragmentMLMDataset,
    IndexedFragmentMLMDataset,
    collate_fragments,
)


def parse_args(*, stage_two: bool = False) -> argparse.Namespace:
    description = "Fine-tune a fragment encoder with masked-base reconstruction." if stage_two else __doc__
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--reference", required=True, help="hg38.2bit or indexed hg38 FASTA")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--metadata", type=Path, help="CSV with base_model_split and hg38_frag_filename columns")
    source.add_argument("--frags", nargs="+", help="Training .frag.gz files or quoted glob(s)")
    p.add_argument("--fragments-dir", type=Path, help="Directory for --metadata files (default: fragments next to the CSV)")
    p.add_argument("--val-frags", nargs="+", default=None, help="Separate validation sample files/glob(s)")
    p.add_argument("--sampler", choices=("indexed", "stream"), default="indexed")
    p.add_argument("--fragments-per-epoch", type=int, default=5000000,
                   help="Total indexed training draws per epoch across all ranks")
    p.add_argument("--val-fragments", type=int, default=50_000)
    p.add_argument("--fragments-per-visit", type=int, default=8)
    p.add_argument("--regions-per-visit", type=int, default=4)
    p.add_argument("--region-bp", type=int, default=2_000)
    p.add_argument("--max-open-files", type=int, default=16)
    p.add_argument("--include-sex-chromosomes", action="store_true")
    p.add_argument("--min-length", type=int, default=70)
    p.add_argument("--max-length", type=int, default=270)
    p.add_argument("--flank", type=int, default=50)
    p.add_argument("--near-cut-bp", type=int, default=10)
    p.add_argument("--mask-prob", type=float, default=0.15)
    p.add_argument("--near-cut-mask-prob", type=float, default=0.15)
    p.add_argument("--rc-prob", type=float, default=0.50)
    p.add_argument("--min-mapq", type=int, default=None)
    p.add_argument("--shuffle-buffer", type=int, default=4096)
    p.add_argument("--batch-size", type=int, default=64, help="Fragments per microbatch per rank")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--steps-per-epoch", type=int, default=None,
                   help="Cap DataLoader batches per epoch; required for stream mode")
    if not stage_two:
        p.add_argument("--hidden-size", type=int, default=256)
        p.add_argument("--num-layers", type=int, default=12)
        p.add_argument("--num-heads", type=int, default=8)
        p.add_argument("--intermediate-size", type=int, default=2048)
        p.add_argument("--position-encoding", choices=("absolute", "rope"), default="rope",
                       help="Learned absolute embeddings or rotary query/key positions")
        p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=3e-5 if stage_two else 3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=100,
                   help="Optimizer updates (not microbatches)")
    p.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation microbatches")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--precision", choices=("auto", "fp32", "bf16", "fp16"), default="auto")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=50, help="Log every N microbatches")
    if stage_two:
        p.add_argument("--output-dir", type=Path,
                       help="Defaults to output/fragment_stage2 for a new run or the checkpoint directory for a resume")
        checkpoint = p.add_mutually_exclusive_group(required=True)
        checkpoint.add_argument("--stage-one-checkpoint", type=Path, help="Trusted stage-one encoder checkpoint")
        checkpoint.add_argument("--resume", type=Path, help="Trusted full stage-two checkpoint")
        p.add_argument("--encoder-loss-weight", type=float,
                       help="Weight of the auxiliary MLM loss (1.0 for a new run, saved value when resuming)")
    else:
        p.add_argument("--output-dir", default="../output/fragment_mlm_15M")
        p.add_argument("--resume", default=None, help="Trusted training checkpoint, e.g. runs/fragment_mlm/last.pt")
    args = p.parse_args()
    if args.metadata is not None and args.val_frags is not None:
        p.error("--metadata defines the validation split; omit --val-frags")
    if args.metadata is None and args.fragments_dir is not None:
        p.error("--fragments-dir requires --metadata")
    positive = ("fragments_per_epoch", "val_fragments", "fragments_per_visit", "regions_per_visit",
                "region_bp", "max_open_files", "batch_size", "epochs", "grad_accum", "log_every")
    if not stage_two:
        positive += ("hidden_size", "num_layers", "num_heads", "intermediate_size")
    for name in positive:
        if getattr(args, name) < 1:
            p.error(f"--{name.replace('_', '-')} must be positive")
    if args.num_workers < 0 or args.warmup_steps < 0:
        p.error("num-workers and warmup-steps must be nonnegative")
    if args.steps_per_epoch is not None and args.steps_per_epoch < 1:
        p.error("--steps-per-epoch must be positive")
    if args.sampler == "stream" and args.steps_per_epoch is None:
        p.error("--steps-per-epoch is required for stream mode (otherwise epochs may be enormous)")
    if args.lr <= 0 or args.weight_decay < 0 or args.grad_clip < 0:
        p.error("lr must be positive, and weight-decay/grad-clip nonnegative")
    return args


def load_metadata_paths(metadata: Path, fragments_dir: Path | None) -> tuple[list[str], list[str]]:
    directory = fragments_dir if fragments_dir is not None else metadata.parent / "fragments"
    paths = {"train": [], "val": []}
    missing = {"train": [], "val": []}
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"base_model_split", "hg38_frag_filename"}
        absent = required.difference(reader.fieldnames or ())
        if absent:
            raise ValueError(f"Metadata CSV is missing columns: {', '.join(sorted(absent))}")
        for row in reader:
            split = (row["base_model_split"] or "").strip()
            if split in {"", "test", "exclude"}:
                continue
            if split not in paths:
                raise ValueError(f"Unknown base_model_split {split!r} on CSV line {reader.line_num}")
            filename = (row["hg38_frag_filename"] or "").strip()
            if not filename:
                raise ValueError(f"Missing hg38_frag_filename on CSV line {reader.line_num}")
            path = directory / filename
            if path.is_file():
                paths[split].append(escape_glob(str(path)))
            else:
                missing[split].append(filename)
    for split in paths:
        if missing[split]:
            examples = ", ".join(missing[split][:3])
            print(f"WARNING: skipping {len(missing[split])} unavailable {split} fragment files "
                  f"under {directory} (first: {examples})", flush=True)
        if not paths[split]:
            raise ValueError(f"No available {split} fragment files from {metadata}")
    return paths["train"], paths["val"]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_dataset(paths: list[str], args: argparse.Namespace, cfg: PreprocessConfig,
                 *, seed: int, validation: bool = False):
    if args.sampler == "indexed":
        return IndexedFragmentMLMDataset(
            fragment_files=paths, reference=args.reference, config=cfg, seed=seed,
            fragments_per_epoch=args.val_fragments if validation else args.fragments_per_epoch,
            fragments_per_visit=args.fragments_per_visit,
            regions_per_visit=args.regions_per_visit, region_bp=args.region_bp,
            max_open_files=args.max_open_files,
            autosomes_only=not args.include_sex_chromosomes,
        )
    return FragmentMLMDataset(paths, args.reference, config=cfg, seed=seed)


def make_loader(dataset, args: argparse.Namespace, *, validation: bool = False,
                workers: int | None = None, distributed: bool = False,
                persistent_workers: bool = True) -> DataLoader:
    if workers is None:
        workers = args.num_workers
    if workers > len(dataset.paths):
        print(f"WARNING: {args.sampler} mode shards files across workers: "
              f"lowering workers {workers} -> {len(dataset.paths)}", flush=True)
        workers = len(dataset.paths)
    return DataLoader(
        dataset, batch_size=args.batch_size, num_workers=workers,
        collate_fn=collate_fragments, pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0 and not validation and persistent_workers,
        generator=torch.Generator() if validation else None,
        multiprocessing_context="spawn" if distributed and workers > 0 else None,
    )


def num_batches_per_epoch(args: argparse.Namespace, workers: int, *, validation: bool = False,
                          world_size: int = 1) -> int:
    if args.sampler == "indexed":
        n = args.val_fragments if validation else args.fragments_per_epoch // world_size
        # IterableDataset workers batch their own records independently.
        k = max(1, workers)
        total = sum(math.ceil((n // k + (w < n % k)) / args.batch_size) for w in range(k))
        return total if validation or args.steps_per_epoch is None else min(total, args.steps_per_epoch)
    if args.steps_per_epoch is None:
        raise ValueError("stream mode needs steps_per_epoch")
    return args.steps_per_epoch


def choose_device_and_amp(args: argparse.Namespace, local_rank: int | None = None) -> tuple[torch.device, torch.dtype | None]:
    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                       "cpu" if args.device == "auto" else args.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available. Run on an allocated GPU node.")
    if dev.type == "cpu":
        if args.precision in ("bf16", "fp16"):
            raise ValueError("This baseline only supports mixed precision on CUDA; use --precision fp32 on CPU")
        return dev, None
    if local_rank is not None:
        dev = torch.device("cuda", local_rank)
        torch.cuda.set_device(dev)
    if args.precision == "fp32":
        return dev, None
    if args.precision == "bf16" or (args.precision == "auto" and torch.cuda.is_bf16_supported()):
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 not supported on this CUDA device")
        return dev, torch.bfloat16
    return dev, torch.float16


def learning_rate(args: argparse.Namespace, update: int, total_updates: int) -> float:
    """Learning rate for 1-based optimizer update: linear warmup, then cosine decay."""
    warmup = min(args.warmup_steps, total_updates)
    if warmup and update <= warmup:
        return args.lr * update / warmup
    if total_updates == warmup:
        return args.lr
    progress = (update - warmup - 1) / max(1, total_updates - warmup - 1)
    return args.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))


def atomic_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic replacement avoids leaving a corrupt checkpoint on interrupted save.
    fd, temp_path = tempfile.mkstemp(prefix=".checkpoint-", suffix=".pt", dir=path.parent)
    os.close(fd)
    try:
        torch.save(obj, temp_path)
        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def save_loss_plot(history: list[tuple[int, float, float | None]], path: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    figure = Figure(figsize=(7, 4), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    epochs, training_losses, validation_losses = zip(*history)
    axis.plot(epochs, training_losses, marker="o", label="Training")
    if any(loss is not None for loss in validation_losses):
        axis.plot(epochs, validation_losses, marker="o", label="Validation")
    axis.set(xlabel="Epoch", ylabel="MLM loss per masked base")
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.savefig(path, dpi=180)


def checkpoint_state(model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                     scaler: torch.amp.GradScaler, args: argparse.Namespace,
                     epoch: int, update: int, best_val: float,
                     loss_history: list[tuple[int, float, float | None]],
                     *, model_config: FragmentModelConfig) -> dict:
    state = {
        "epoch": epoch, "global_step": update, "best_val": best_val,
        "loss_history": loss_history,
        "model_config": asdict(model_config), "train_args": vars(args),
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
    }
    device = next(model.parameters()).device
    if device.type == "cuda":
        state["cuda_rng_device_state"] = torch.cuda.get_rng_state(device)
    return state


def restore_rng(state: dict) -> None:
    if "torch_rng_state" in state:
        torch.set_rng_state(state["torch_rng_state"].cpu())
    if "numpy_rng_state" in state:
        np.random.set_state(state["numpy_rng_state"])
    if "python_rng_state" in state:
        random.setstate(state["python_rng_state"])
    if torch.cuda.is_available():
        if "cuda_rng_device_state" in state:
            torch.cuda.set_rng_state(state["cuda_rng_device_state"])
        elif state.get("cuda_rng_state"):
            torch.cuda.set_rng_state(state["cuda_rng_state"][0])


def get_stats(outputs: dict, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    selected = labels.ne(IGNORE_INDEX)
    count = selected.sum()
    correct = (outputs["logits"].detach().argmax(dim=-1)[selected] == labels[selected]).sum()
    loss_sum = outputs["loss"].detach() * count
    return loss_sum, correct, count


def flush_gradients(model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                    scaler: torch.amp.GradScaler, pending: int, args: argparse.Namespace,
                    update: int, total_updates: int) -> tuple[int, float]:
    if pending < 1:
        return update, optimizer.param_groups[0]["lr"]
    scaler.unscale_(optimizer)
    # Losses were divided by grad_accum; correct a shorter final accumulation.
    if pending != args.grad_accum:
        factor = args.grad_accum / pending
        for param in model.parameters():
            if param.grad is not None:
                param.grad.mul_(factor)
    if args.grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
    lr = learning_rate(args, update + 1, total_updates)
    for group in optimizer.param_groups:
        group["lr"] = lr
    old_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    # fp16 scaler may skip an update on inf/nan gradients.
    skipped = scaler.is_enabled() and scaler.get_scale() < old_scale
    optimizer.zero_grad(set_to_none=True)
    return update + (0 if skipped else 1), lr


def report_totals(totals: torch.Tensor, examples: int, distributed: bool) -> list[float]:
    combined = torch.cat((totals, totals.new_tensor([examples])))
    if distributed:
        dist.all_reduce(combined)
    return combined.tolist()


def run_epoch(model: FragmentMLM | DistributedDataParallel, loader: DataLoader, args: argparse.Namespace,
              device: torch.device, amp_dtype: torch.dtype | None,
              *, training: bool, optimizer: torch.optim.Optimizer | None = None,
              scaler: torch.amp.GradScaler | None = None,
              global_step: int = 0, total_updates: int = 1,
              batch_limit: int | None = None) -> tuple[dict, int]:
    model.train(training)
    if training and (optimizer is None or scaler is None):
        raise ValueError("Training requires optimizer and scaler")
    if training:
        optimizer.zero_grad(set_to_none=True)
    distributed = isinstance(model, DistributedDataParallel)
    primary = not distributed or dist.get_rank() == 0
    totals = torch.zeros(3, device=device, dtype=torch.float64)  # loss_sum, correct, targets
    batches, examples, pending = 0, 0, 0
    tick = time.monotonic()
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for batch in islice(loader, batch_limit):
            ids = batch["input_ids"].to(device, non_blocking=True)
            attention = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            # Explicit attention mask and correct ignore labels avoid padding loss.
            if ((labels != IGNORE_INDEX) & (attention == 0)).any():
                raise ValueError("Preprocessing returned labels on padded positions")
            autocast = (torch.autocast(device_type="cuda", dtype=amp_dtype)
                        if amp_dtype is not None else nullcontext())
            accumulating = pending + 1 < args.grad_accum and batches + 1 != batch_limit
            synchronize = model.no_sync() if distributed and accumulating else nullcontext()
            with synchronize:
                with autocast:
                    outputs = model(input_ids=ids, attention_mask=attention, labels=labels)
                    loss = outputs["loss"]
                if not torch.isfinite(loss).item():
                    raise FloatingPointError(f"Nonfinite MLM loss at batch {batches + 1}: {loss.item()}")
                for j, value in enumerate(get_stats(outputs, labels)):
                    totals[j] += value.to(torch.float64)
                if training:
                    scaler.scale(loss / args.grad_accum).backward()
            if training:
                pending += 1
                if pending == args.grad_accum:
                    global_step, _ = flush_gradients(
                        model, optimizer, scaler, pending, args, global_step, total_updates)
                    pending = 0
            examples += ids.shape[0]
            batches += 1
            if training and batches % args.log_every == 0:
                loss_sum, correct, masked, total_examples = report_totals(totals, examples, distributed)
                if primary:
                    print(f"  batch {batches} | loss {loss_sum / max(1, masked):.4f} "
                          f"| masked accuracy {correct / max(1, masked):.3f} "
                          f"| update {global_step} | {total_examples / max(1e-6, time.monotonic()-tick):.1f} fragments/s",
                          flush=True)
    if training and pending:
        global_step, _ = flush_gradients(model, optimizer, scaler, pending, args, global_step, total_updates)
    loss_sum, correct, masked, total_examples = report_totals(totals, examples, distributed)
    if batches == 0 or masked == 0:
        raise RuntimeError("No usable MLM batches. Check fragment filters and reference/index paths.")
    metrics = {
        "loss": loss_sum / masked,
        "masked_accuracy": correct / masked,
        "masked_tokens": int(masked),
        "fragments": int(total_examples),
        "batches": batches,
        "elapsed_seconds": time.monotonic() - tick,
    }
    return metrics, global_step


def main() -> None:
    launch(parse_args(), train)


def launch(args: argparse.Namespace, train_fn) -> None:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    if distributed and args.sampler != "indexed":
        raise ValueError("Distributed training requires the indexed sampler for equal batch counts on all ranks")
    if distributed and args.fragments_per_epoch % world_size:
        raise ValueError("--fragments-per-epoch must be divisible by the number of distributed ranks")
    local_rank = int(os.environ["LOCAL_RANK"]) if distributed else None
    device, amp_dtype = choose_device_and_amp(args, local_rank)
    if distributed:
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
    try:
        train_fn(args, device, amp_dtype, dist.get_rank() if distributed else 0, world_size)
    finally:
        if distributed:
            dist.destroy_process_group()


def prepare_loaders(args: argparse.Namespace, rank: int, world_size: int,
                    *, persistent_workers: bool = True) -> tuple[DataLoader, DataLoader | None, int]:
    distributed = world_size > 1
    primary = rank == 0
    train_paths, val_paths = args.frags, args.val_frags
    if args.metadata is not None:
        train_paths, val_paths = load_metadata_paths(args.metadata, args.fragments_dir)
    seed_everything(args.seed + rank)
    prep_cfg = PreprocessConfig(
        min_length=args.min_length, max_length=args.max_length, flank=args.flank,
        near_cut_bp=args.near_cut_bp, mask_prob=args.mask_prob,
        near_cut_mask_prob=args.near_cut_mask_prob,
        reverse_complement_prob=args.rc_prob, min_mapq=args.min_mapq,
        shuffle_buffer=args.shuffle_buffer,
    )
    train_ds = make_dataset(train_paths, args, prep_cfg, seed=args.seed + rank)
    train_file_count = len(train_ds.paths)
    val_ds = (make_dataset(val_paths, args, prep_cfg, seed=args.seed + 10_000, validation=True)
              if primary and val_paths else None)
    if val_ds:
        overlap = {str(Path(p).resolve()) for p in train_ds.paths} & {str(Path(p).resolve()) for p in val_ds.paths}
        if overlap:
            raise ValueError(f"Training and validation fragment files overlap: {sorted(overlap)[:3]}")
    workers = None
    if distributed:
        if train_file_count < world_size:
            raise ValueError("Distributed training needs at least one training file per rank")
        # Use equal worker counts so each rank batches its fixed quota the same way.
        workers = min(args.num_workers, train_file_count // world_size)
        train_ds.paths = train_ds.paths[rank::world_size]
        train_ds.fragments_per_epoch //= world_size
    train_loader = make_loader(train_ds, args, workers=workers, distributed=distributed,
                               persistent_workers=persistent_workers)
    val_loader = (make_loader(val_ds, args, validation=True, distributed=distributed)
                  if val_ds is not None else None)
    return train_loader, val_loader, train_file_count


def train(args: argparse.Namespace, device: torch.device, amp_dtype: torch.dtype | None,
          rank: int, world_size: int) -> None:
    distributed = world_size > 1
    primary = rank == 0
    train_loader, val_loader, train_file_count = prepare_loaders(args, rank, world_size)
    train_ds = train_loader.dataset
    val_ds = val_loader.dataset if val_loader is not None else None

    cfg = FragmentModelConfig(
        hidden_size=args.hidden_size, num_layers=args.num_layers,
        num_heads=args.num_heads, intermediate_size=args.intermediate_size,
        dropout=args.dropout,
        max_position_embeddings=max(512, args.max_length + 2 * args.flank + 3),
        position_encoding=args.position_encoding,
    )
    model = FragmentMLM(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    batch_limit = num_batches_per_epoch(args, train_loader.num_workers, world_size=world_size)
    val_limit = (num_batches_per_epoch(args, val_loader.num_workers, validation=True)
                 if val_loader is not None and args.sampler == "indexed" else args.steps_per_epoch)
    total_updates = math.ceil(batch_limit / args.grad_accum) * args.epochs
    output_dir = Path(args.output_dir)
    if primary:
        output_dir.mkdir(parents=True, exist_ok=True)
    start_epoch, global_step, best_val = 0, 0, float("inf")
    loss_history = []
    loss_plot = output_dir / "loss.png"
    plot_available = primary and find_spec("matplotlib") is not None
    if primary and not plot_available:
        print("WARNING: Matplotlib unavailable; checkpoints will still record loss history.", flush=True)

    if args.resume:
        # The pickle-based checkpoint format is only safe for your own trusted checkpoints.
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        saved_config = {"position_encoding": "absolute", **(state.get("model_config") or {})}
        if saved_config != asdict(cfg):
            raise ValueError("Checkpoint architecture differs from CLI arguments")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state.get("scaler", {}))
        start_epoch = int(state["epoch"]) + 1
        global_step = int(state["global_step"])
        best_val = float(state.get("best_val", float("inf")))
        loss_history = state.get("loss_history", [])
        if primary:
            restore_rng(state)
        else:
            seed_everything(args.seed + rank + start_epoch * world_size)
        if plot_available and loss_history:
            save_loss_plot(loss_history, loss_plot)
        if start_epoch >= args.epochs:
            if primary:
                print(f"Checkpoint already finished epoch {start_epoch}; increase --epochs to continue.")
            return
        if primary:
            print(f"Resuming after epoch {start_epoch}; optimizer update {global_step}", flush=True)
            print("NOTE: random training streams are not restored exactly with workers or multiple ranks", flush=True)

    # Rotary tables are constant and built identically on every rank.
    train_model = (DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None,
                                          broadcast_buffers=False)
                   if distributed else model)
    if primary:
        print(f"Device={device}, precision={str(amp_dtype) if amp_dtype else 'fp32'}, ranks={world_size}, "
              f"position_encoding={cfg.position_encoding}, params={sum(p.numel() for p in model.parameters()):,}",
              flush=True)
        print(f"Train files={train_file_count}, validation files={len(val_ds.paths) if val_ds else 0}, "
              f"sampler={args.sampler}, batches/epoch~{batch_limit}, updates over run~{total_updates}", flush=True)
        print(f"Checkpoint directory: {output_dir.resolve()}", flush=True)

    for epoch in range(start_epoch, args.epochs):
        # For num_workers=0 this controls a deterministic epoch reset.
        # For persistent_workers=True, worker-local RNG states continue instead.
        train_ds.set_epoch(epoch)
        if primary:
            print(f"\nEpoch {epoch+1}/{args.epochs}", flush=True)
        train_metrics, global_step = run_epoch(
            train_model, train_loader, args, device, amp_dtype, training=True,
            optimizer=optimizer, scaler=scaler, global_step=global_step,
            total_updates=total_updates, batch_limit=batch_limit,
        )
        if not primary:
            dist.barrier()
            continue
        print(f"  train: loss={train_metrics['loss']:.4f} "
              f"accuracy={train_metrics['masked_accuracy']:.3f} "
              f"fragments={train_metrics['fragments']:,} "
              f"time={train_metrics['elapsed_seconds']:.1f}s", flush=True)

        val_loss = None
        if val_loader is not None:
            # Reset the dataset RNG for single-process loading and the worker seeds for multiprocessing.
            val_ds.set_epoch(0)
            val_loader.generator.manual_seed(val_ds.seed)
            val_metrics, _ = run_epoch(
                model, val_loader, args, device, amp_dtype,
                training=False, batch_limit=val_limit,
            )
            print(f"  val:   loss={val_metrics['loss']:.4f} "
                  f"accuracy={val_metrics['masked_accuracy']:.3f} "
                  f"fragments={val_metrics['fragments']:,}", flush=True)
            val_loss = val_metrics["loss"]
        loss_history.append((epoch + 1, train_metrics["loss"], val_loss))
        improved = val_loss is not None and val_loss < best_val
        if improved:
            best_val = val_loss
        state = checkpoint_state(model, optimizer, scaler, args, epoch, global_step, best_val,
                                 loss_history, model_config=cfg)
        if improved:
            atomic_save(state, output_dir / "best.pt")
            print("  saved best.pt", flush=True)
        atomic_save(state, output_dir / "last.pt")
        print("  saved last.pt", flush=True)
        if plot_available:
            save_loss_plot(loss_history, loss_plot)
            print("  updated loss.png", flush=True)
        if distributed:
            dist.barrier()

    if primary:
        print("Training complete.", flush=True)


if __name__ == "__main__":
    main()
