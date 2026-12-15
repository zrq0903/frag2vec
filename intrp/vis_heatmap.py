#!/usr/bin/env python3
"""Plot Frag2Vec token attention for three single-base masks on one fragment."""

from __future__ import annotations

import argparse
from contextlib import closing
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import PowerNorm
import numpy as np
import torch
from torch.nn import functional as F

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "utils"))

from linear_probes import load_encoder, make_dataset
from models import CLS, CUT, MASK, T, restore_masked_bases
from train_base import load_metadata_paths


MODEL_DIR = PROJECT / "output" / "fragment_mlm_2"
SHARED_DATA = Path("/dcai/projects/iu_0082/shared_data")
DISTANCES = (1, 2, 3)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=MODEL_DIR / "best.pt")
    parser.add_argument("--reference", type=Path, default=SHARED_DATA / "references/hg38.2bit")
    parser.add_argument("--metadata", type=Path,
                        default=SHARED_DATA / "finaleDB/finaledb_real_metadata.csv")
    parser.add_argument("--fragments-dir", type=Path)
    parser.add_argument("--output", type=Path, default=MODEL_DIR / "token_attention.pdf")
    parser.add_argument("--layers", nargs="+", type=int,
                        help="Layer numbers starting at 1, or -1 for the last (default all)")
    parser.add_argument("--heads", nargs="+", type=int,
                        help="Head numbers starting at 1 (default all)")
    parser.add_argument("--seed", type=int, default=42, help="Seed for held-out fragment sampling")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def select_numbers(values, total, name):
    numbers = range(1, total + 1) if values is None else values
    if any(not 1 <= number <= total for number in numbers):
        raise SystemExit(f"--{name} must be in 1..{total}")
    return tuple(sorted(set(numbers)))


def attention_weights(block, hidden, rotary=None):
    """Reconstruct evaluation-time attention for a batch without padding."""
    attention = block.self_attn
    batch, length, _ = hidden.shape
    qkv = F.linear(hidden, attention.in_proj_weight, attention.in_proj_bias)
    qkv = qkv.reshape(batch, length, 3, attention.num_heads, attention.head_dim)
    query, key = qkv[:, :, :2].permute(2, 0, 3, 1, 4)
    if rotary is not None:
        cos, sin = (table.to(query.dtype) for table in rotary)
        query = block._rotate(query, cos, sin)
        key = block._rotate(key, cos, sin)
    logits = (query / math.sqrt(attention.head_dim)) @ key.transpose(-2, -1)
    return logits.softmax(dim=-1)


@torch.inference_mode()
def collect_attention(model, tokens, targets, layers, heads):
    masked = tokens.repeat(len(targets), 1)
    masked[torch.arange(len(targets), device=tokens.device), targets] = MASK
    _, states, _ = model._encode(
        masked, target_layer=layers[-1] - 1, output_hidden_states=True
    )
    rotary = None
    if model.config.position_encoding == "rope":
        length = len(tokens)
        rotary = model._rotary_cos[:length], model._rotary_sin[:length]
    head_indices = torch.tensor(heads, device=tokens.device) - 1
    weights = {}
    for layer in layers:
        matrices = attention_weights(model.layers[layer - 1], states[layer - 1], rotary)
        weights[layer] = matrices.index_select(1, head_indices).cpu().numpy()
    return weights


def label_tokens(ax, cuts, *, query_axis=False):
    ticks = (0, *cuts)
    labels = ("[CLS]", "Left [CUT]", "Right [CUT]")
    ax.set_xticks(ticks, labels, rotation=35, ha="right")
    if query_axis:
        ax.set_yticks(ticks, labels)


def plot_profiles(pdf, profiles, target, cuts, layers, heads, norm, title, *, columns):
    head_rows = len(layers) * len(heads)
    height = min(16, 3.4 + head_rows * 0.1)
    rows = math.ceil(len(profiles) / columns)
    fig, grid = plt.subplots(rows, columns, squeeze=False, figsize=(13, height * rows),
                             layout="constrained")
    axes = list(grid.flat)
    head_count = len(heads)
    layer_centers = np.arange(len(layers)) * head_count + (head_count - 1) / 2
    for ax, (subtitle, values) in zip(axes, profiles):
        image = ax.imshow(values, norm=norm, cmap="magma", aspect="auto",
                          interpolation="nearest")
        for boundary in range(head_count, head_rows, head_count):
            ax.axhline(boundary - 0.5, color="white", alpha=0.5, linewidth=0.6)
        ax.axvline(target, color="#46d9ef", linestyle=":", linewidth=0.8)
        label_tokens(ax, cuts)
        ax.set(yticks=layer_centers, yticklabels=[str(layer) for layer in layers],
               title=subtitle, xlabel="Token position")
    for ax in grid[:, 0]:
        ax.set_ylabel("Layer")
    head_labels = ", ".join(map(str, heads))
    fig.suptitle(f"{title} · heads {head_labels} within each layer, top to bottom")
    fig.colorbar(image, ax=axes, label="Attention weight", shrink=0.8)
    pdf.savefig(fig)
    plt.close(fig)


def plot_matrices(pdf, weights, target, cuts, heads, norm, title):
    columns = min(4, len(heads))
    rows = math.ceil(len(heads) / columns)
    fig, grid = plt.subplots(rows, columns, squeeze=False, layout="constrained",
                             figsize=(max(7, 3.7 * columns + 1), 3.5 * rows))
    axes = list(grid.flat)
    for ax, matrix, head in zip(axes, weights, heads):
        image = ax.imshow(matrix, norm=norm, cmap="magma", interpolation="nearest")
        ax.axhline(target, color="#46d9ef", linestyle=":", linewidth=0.8)
        ax.axvline(target, color="#46d9ef", linestyle=":", linewidth=0.8)
        label_tokens(ax, cuts, query_axis=True)
        ax.set_title(f"Head {head}")
    for ax in axes[len(heads):]:
        ax.set_visible(False)
    fig.suptitle(f"{title} · dotted lines mark [MASK]")
    fig.supxlabel("Key token")
    fig.supylabel("Query token")
    fig.colorbar(image, ax=axes[:len(heads)], label="Attention weight", shrink=0.8)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    args = parse_args()
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    if args.output.suffix.lower() != ".pdf":
        raise SystemExit("--output must be a .pdf path")
    device = torch.device(device_name)
    model, config, saved_args = load_encoder(args.checkpoint, -1, device)
    requested_layers = args.layers
    if requested_layers is not None:
        requested_layers = [
            model.config.num_layers if layer == -1 else layer for layer in requested_layers
        ]
    layers = select_numbers(requested_layers, model.config.num_layers, "layers")
    heads = select_numbers(args.heads, model.config.num_heads, "heads")

    _, validation = load_metadata_paths(args.metadata, args.fragments_dir)
    dataset = make_dataset(validation, args.reference, config, saved_args,
                           count=1, seed=args.seed, index_open_errors_only=True)
    with closing(iter(dataset)) as fragments:
        sample = next(fragments, None)
    if sample is None:
        raise SystemExit("No held-out fragment was available")
    tokens = restore_masked_bases(sample["input_ids"], sample["labels"])
    cuts = tokens.eq(CUT).nonzero(as_tuple=True)[0].tolist()
    if tokens[0] != CLS or len(cuts) != 2 or cuts[1] - cuts[0] <= max(DISTANCES):
        raise SystemExit("Expected [CLS], two cuts, and at least three bases inside the fragment")
    targets = [cuts[0] + distance for distance in DISTANCES]
    bases = tokens[targets].tolist()
    if any(base < 0 or base > T for base in bases):
        raise SystemExit("Expected DNA bases at all three target positions")

    weights = collect_attention(model, tokens.to(device), targets, layers, heads)
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=max(float(w.max()) for w in weights.values()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(args.output) as pdf:
        for index, (distance, target, base) in enumerate(zip(DISTANCES, targets, bases)):
            title = (f"{sample['fragment_length']} bp fragment · +{distance} bp masked "
                     f"· true base {'ACGT'[base]}")
            by_layer = {layer: weights[layer][index] for layer in layers}
            # Keep each layer and head separate in the focused views.
            by_head = np.concatenate(list(by_layer.values()))
            cls_profiles = (
                ("[CLS] → tokens", by_head[:, 0, :]),
                ("Tokens → [CLS]", by_head[:, :, 0]),
                ("[MASK] → tokens", by_head[:, target, :]),
            )
            plot_profiles(pdf, cls_profiles, target, cuts, layers, heads, norm, title, columns=3)
            left, right = cuts
            cut_profiles = (
                ("Left [CUT] → tokens", by_head[:, left, :]),
                ("Tokens → left [CUT]", by_head[:, :, left]),
                ("Right [CUT] → tokens", by_head[:, right, :]),
                ("Tokens → right [CUT]", by_head[:, :, right]),
            )
            plot_profiles(pdf, cut_profiles, target, cuts, layers, heads, norm, title, columns=2)
            for layer in layers:
                plot_matrices(pdf, by_layer[layer], target, cuts, heads, norm,
                              f"{title} · layer {layer}")
        pages = pdf.get_pagecount()
    print(f"Wrote {pages} pages to {args.output}")


if __name__ == "__main__":
    main()
