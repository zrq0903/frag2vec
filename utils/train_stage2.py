"""Fine-tune a pretrained fragment encoder with the stage-two decoder."""

from __future__ import annotations

from contextlib import nullcontext
from itertools import islice
import math
from pathlib import Path
import time

import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel

from models import IGNORE_INDEX, FragmentMLM, FragmentModelConfig
from models_finetune import FragmentFinetune
from train_base import (
    atomic_save, checkpoint_state, flush_gradients, launch, num_batches_per_epoch,
    parse_args, prepare_loaders, report_totals, seed_everything,
)


def batch_totals(outputs, encoder_labels):
    encoder_count = encoder_labels.ne(IGNORE_INDEX).sum()
    decoder_labels = outputs["decoder_labels"]
    selected = decoder_labels.ne(IGNORE_INDEX)
    near = selected & outputs["decoder_near_cut"]
    far = selected & ~outputs["decoder_near_cut"]
    correct = outputs["logits"].detach().argmax(dim=-1).eq(decoder_labels)
    decoder_count = selected.sum()
    return torch.stack((
        outputs["encoder_loss"].detach() * encoder_count, encoder_count,
        outputs["decoder_loss"].detach() * decoder_count, decoder_count,
        (correct & near).sum(), near.sum(), (correct & far).sum(), far.sum(),
    ))


def summarize(totals, examples, distributed, weight):
    enc_sum, enc_n, dec_sum, dec_n, near_ok, near_n, far_ok, far_n, n = report_totals(
        totals, examples, distributed,
    )
    encoder_loss = enc_sum / max(1, enc_n)
    decoder_loss = dec_sum / max(1, dec_n)
    return {
        "loss": decoder_loss + weight * encoder_loss,
        "encoder_loss": encoder_loss,
        "decoder_loss": decoder_loss,
        "decoder_targets": int(dec_n),
        "near_accuracy": near_ok / near_n if near_n else None,
        "far_accuracy": far_ok / far_n if far_n else None,
        "fragments": int(n),
    }


def format_metrics(metrics):
    near, far = metrics["near_accuracy"], metrics["far_accuracy"]
    near_text = f"{near:.3f}" if near is not None else "n/a"
    far_text = f"{far:.3f}" if far is not None else "n/a"
    return (f"loss={metrics['loss']:.4f} encoder={metrics['encoder_loss']:.4f} "
            f"decoder={metrics['decoder_loss']:.4f} near_cut_acc={near_text} "
            f"other_acc={far_text} fragments={metrics['fragments']:,}")


def run_epoch(model, loader, args, device, amp_dtype, *, batch_limit,
              optimizer=None, scaler=None, global_step=0, total_updates=1,
              generator=None):
    training = optimizer is not None
    model.train(training)
    distributed = isinstance(model, DistributedDataParallel)
    primary = not distributed or dist.get_rank() == 0
    totals = torch.zeros(8, device=device, dtype=torch.float64)
    examples = pending = 0
    tick = time.monotonic()
    if training:
        optimizer.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(training):
        for batches, batch in enumerate(islice(loader, batch_limit), start=1):
            ids, valid, labels = (batch[key].to(device, non_blocking=True)
                                  for key in ("input_ids", "attention_mask", "labels"))
            accumulating = pending + 1 < args.grad_accum and batches != batch_limit
            sync = model.no_sync() if distributed and accumulating else nullcontext()
            autocast = (torch.autocast(device_type="cuda", dtype=amp_dtype)
                        if amp_dtype is not None else nullcontext())
            with sync:
                with autocast:
                    outputs = model(ids, valid, labels, generator=generator)
                    loss = outputs["loss"]
                if not torch.isfinite(loss).item():
                    raise FloatingPointError(f"Nonfinite stage-two loss at batch {batches}: {loss.item()}")
                if training:
                    scaler.scale(loss / args.grad_accum).backward()
            totals += batch_totals(outputs, labels)
            examples += ids.shape[0]
            if training:
                pending += 1
                if pending == args.grad_accum:
                    global_step, _ = flush_gradients(
                        model, optimizer, scaler, pending, args, global_step, total_updates,
                    )
                    pending = 0
                if batches % args.log_every == 0:
                    metrics = summarize(totals, examples, distributed, args.encoder_loss_weight)
                    if primary:
                        print(f"  batch {batches} | {format_metrics(metrics)} | update {global_step}", flush=True)
    if pending:
        global_step, _ = flush_gradients(model, optimizer, scaler, pending, args, global_step, total_updates)
    metrics = summarize(totals, examples, distributed, args.encoder_loss_weight)
    if not metrics["decoder_targets"]:
        raise RuntimeError("No decoder targets in this epoch. Check the fragment inputs and batch limit.")
    metrics["elapsed_seconds"] = time.monotonic() - tick
    return metrics, global_step


def load_model(args):
    if args.resume is None:
        args.encoder_loss_weight = 1.0 if args.encoder_loss_weight is None else args.encoder_loss_weight
        return FragmentFinetune.from_stage_one_checkpoint(
            args.stage_one_checkpoint, encoder_loss_weight=args.encoder_loss_weight,
        ), None

    state = torch.load(args.resume, map_location="cpu", weights_only=False)
    if state.get("stage") != 2:
        raise ValueError("--resume requires a full stage-two checkpoint (last.pt or best.pt)")
    weight = state["train_args"]["encoder_loss_weight"]
    if args.encoder_loss_weight is not None and args.encoder_loss_weight != weight:
        raise ValueError("--encoder-loss-weight must match the stage-two checkpoint when resuming")
    args.encoder_loss_weight = weight
    encoder = FragmentMLM(FragmentModelConfig(**state["model_config"]))
    model = FragmentFinetune(encoder, encoder_loss_weight=weight)
    model.load_state_dict(state["model"])
    return model, state


def train(args, device, amp_dtype, rank, world_size):
    primary = rank == 0
    distributed = world_size > 1
    if args.output_dir is None:
        args.output_dir = (args.resume.parent if args.resume is not None else
                           Path(__file__).resolve().parents[1] / "output" / "fragment_stage2")
    # Give each epoch its own worker streams so an epoch-boundary resume can
    # recreate training masks and fragment sampling with the same settings.
    train_loader, val_loader, train_file_count = prepare_loaders(
        args, rank, world_size, persistent_workers=False,
    )
    model, state = load_model(args)
    cfg = model.encoder.config
    if args.max_length + 2 * args.flank + 3 > cfg.max_position_embeddings:
        raise ValueError("The fragment length and flank settings exceed the checkpoint's sequence capacity")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    batch_limit = num_batches_per_epoch(args, train_loader.num_workers, world_size=world_size)
    total_updates = math.ceil(batch_limit / args.grad_accum) * args.epochs
    start_epoch, global_step, best_val, history = 0, 0, float("inf"), []
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        if scaler.is_enabled() and state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"] + 1
        global_step, best_val, history = state["global_step"], state["best_val"], state["loss_history"]
        del state
    if start_epoch >= args.epochs:
        if primary:
            print(f"Checkpoint already finished epoch {start_epoch}. Increase --epochs to continue.", flush=True)
        return

    train_model = (DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None,
                                          broadcast_buffers=False)
                   if distributed else model)
    if primary:
        print(f"Device={device}, precision={amp_dtype or 'fp32'}, ranks={world_size}, "
              f"train files={train_file_count}, encoder loss weight={args.encoder_loss_weight:g}, "
              f"checkpoint directory={args.output_dir.resolve()}", flush=True)

    for epoch in range(start_epoch, args.epochs):
        seed_everything(args.seed + epoch * world_size + rank)
        train_loader.dataset.set_epoch(epoch)
        if primary:
            print(f"\nEpoch {epoch + 1}/{args.epochs}", flush=True)
        metrics, global_step = run_epoch(
            train_model, train_loader, args, device, amp_dtype, batch_limit=batch_limit,
            optimizer=optimizer, scaler=scaler, global_step=global_step, total_updates=total_updates,
        )
        if primary:
            print(f"  train: {format_metrics(metrics)} time={metrics['elapsed_seconds']:.1f}s", flush=True)
            val_loss = None
            if val_loader is not None:
                val_ds = val_loader.dataset
                val_ds.set_epoch(0)
                val_loader.generator.manual_seed(val_ds.seed)
                decoder_rng = torch.Generator(device=device).manual_seed(val_ds.seed)
                val_limit = num_batches_per_epoch(args, val_loader.num_workers, validation=True)
                val_metrics, _ = run_epoch(
                    model, val_loader, args, device, amp_dtype, batch_limit=val_limit, generator=decoder_rng,
                )
                print(f"  val:   {format_metrics(val_metrics)}", flush=True)
                val_loss = val_metrics["loss"]

            history.append((epoch + 1, metrics["loss"], val_loss))
            improved = val_loss is not None and val_loss < best_val
            if improved:
                best_val = val_loss
            state = checkpoint_state(model, optimizer, scaler, args, epoch, global_step, best_val,
                                     history, model_config=cfg)
            state["stage"] = 2
            export = {"model": model.encoder.state_dict(), "model_config": state["model_config"],
                      "train_args": state["train_args"]}
            for name in (("best", "last") if improved else ("last",)):
                atomic_save(state, args.output_dir / f"{name}.pt")
                atomic_save(export, args.output_dir / f"encoder_{name}.pt")
                print(f"  saved {name}.pt and encoder_{name}.pt", flush=True)
        if distributed:
            dist.barrier()


if __name__ == "__main__":
    launch(parse_args(stage_two=True), train)
