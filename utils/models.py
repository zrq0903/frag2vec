"""Encoder-only nucleotide Transformer for cfDNA fragment masked-language modeling.

Compatible with the ``collate_fragments`` batches in preprocess.py and
preprocess_indexed.py.  Token vocabulary (must match those files):

    A=0, C=1, G=2, T=3, PAD=4, CLS=5, CUT=6, MASK=7

Input: [CLS] left_flank [CUT] fragment_body [CUT] right_flank
Labels: original base IDs (0..3) at masked positions; -100 elsewhere.

The MLM prediction head predicts the FOUR DNA bases, not special tokens.
The two [CUT] markers are part of the encoder input, never decoder targets.

Quick training step::

    model = FragmentMLM(FragmentModelConfig()).to(device)
    batch = next(iter(loader))   # collate_fragments from preprocess.py
    inputs = {k: batch[k].to(device) for k in ("input_ids", "attention_mask", "labels")}
    result = model(**inputs)
    result["loss"].backward()

Extract embeddings from unmasked sequences::

    original_ids = restore_masked_bases(batch["input_ids"], batch["labels"])
    model.eval()
    with torch.inference_mode():
        z = model.extract_embeddings(
            original_ids.to(device),
            batch["attention_mask"].to(device),
            layer=4, pooling="cuts_body_concat",
        )

``layer=0`` is the input embedding layer, ``layer=4`` is after transformer
block 4, and ``layer=-1`` is the last transformer block.

The ``window_concat`` strategy is inspired by LEAF-1's spatial pooling. It
concatenates a mean for each flank and three means for the fragment body,
followed by CLS and the two CUT states, producing 8 * hidden_size features.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


# Match preprocess.py exactly; don't import it because the model only needs torch.
A, C, G, T = 0, 1, 2, 3
PAD, CLS, CUT, MASK = 4, 5, 6, 7
VOCAB_SIZE = 8
NUM_BASES = 4
IGNORE_INDEX = -100


@dataclass(frozen=True)
class FragmentModelConfig:
    """Default is a reasonably small baseline; change for larger experiments."""

    vocab_size: int = VOCAB_SIZE
    hidden_size: int = 256
    num_layers: int = 6
    num_heads: int = 8
    intermediate_size: int = 1024
    max_position_embeddings: int = 512  # max expected 270 + 2*50 + 3 = 373
    dropout: float = 0.1
    layer_norm_eps: float = 1e-5
    position_encoding: str = "absolute"

    def __post_init__(self) -> None:
        if self.vocab_size != VOCAB_SIZE:
            raise ValueError(f"Preprocessing uses exactly {VOCAB_SIZE} token IDs")
        if min(self.hidden_size, self.num_layers, self.num_heads,
               self.intermediate_size, self.max_position_embeddings) < 1:
            raise ValueError("Model dimensions and layer counts must be positive")
        if self.hidden_size % self.num_heads:
            raise ValueError("hidden_size must be divisible by num_heads")
        if self.position_encoding not in {"absolute", "rope"}:
            raise ValueError("position_encoding must be 'absolute' or 'rope'")
        if self.position_encoding == "rope" and (self.hidden_size // self.num_heads) % 2:
            raise ValueError("RoPE requires an even number of dimensions per attention head")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.layer_norm_eps <= 0:
            raise ValueError("layer_norm_eps must be positive")


class _RotaryEncoderLayer(nn.TransformerEncoderLayer):
    """Use the standard encoder parameters with rotary queries and keys."""

    @staticmethod
    def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        even = x[..., 0::2]
        odd = x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)

    def forward(self, src: torch.Tensor, valid: torch.Tensor,
                cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        attention = self.self_attn
        batch, length, _ = src.shape
        qkv = F.linear(src, attention.in_proj_weight, attention.in_proj_bias)
        qkv = qkv.reshape(batch, length, 3, attention.num_heads, attention.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        cos, sin = cos.to(query.dtype), sin.to(query.dtype)
        attended = F.scaled_dot_product_attention(
            self._rotate(query, cos, sin), self._rotate(key, cos, sin), value,
            attn_mask=valid[:, None, None, :],
            dropout_p=attention.dropout if self.training else 0.0,
        )
        attended = attention.out_proj(attended.transpose(1, 2).reshape_as(src))
        x = self.norm1(src + self.dropout1(attended))
        feed_forward = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.norm2(x + self.dropout2(feed_forward))


class FragmentMLM(nn.Module):
    """Bidirectional Transformer encoder with a linear masked-base head.

    No autoregressive decoder or reconstruction Transformer is used.
    Input shape is ``[batch, seq_len]``; logits are ``[batch, seq_len, 4]``.
    """

    def __init__(self, config: FragmentModelConfig | None = None):
        super().__init__()
        self.config = config or FragmentModelConfig()
        cfg = self.config

        self.token_embedding = nn.Embedding(
            cfg.vocab_size, cfg.hidden_size, padding_idx=PAD
        )
        self.position_embedding = None
        layer_class = nn.TransformerEncoderLayer
        if cfg.position_encoding == "absolute":
            self.position_embedding = nn.Embedding(cfg.max_position_embeddings, cfg.hidden_size)
        else:
            layer_class = _RotaryEncoderLayer
            head_dim = cfg.hidden_size // cfg.num_heads
            positions = torch.arange(cfg.max_position_embeddings, dtype=torch.float32)
            inv_frequencies = 10_000 ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
            angles = torch.outer(positions, inv_frequencies)
            self.register_buffer("_rotary_cos", angles.cos(), persistent=False)
            self.register_buffer("_rotary_sin", angles.sin(), persistent=False)
        self.embedding_norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.embedding_dropout = nn.Dropout(cfg.dropout)

        self.layers = nn.ModuleList([
            layer_class(
                d_model=cfg.hidden_size,
                nhead=cfg.num_heads,
                dim_feedforward=cfg.intermediate_size,
                dropout=cfg.dropout,
                activation="gelu",
                layer_norm_eps=cfg.layer_norm_eps,
                batch_first=True,
                norm_first=False,  # Each block emits normalized states.
            )
            for _ in range(cfg.num_layers)
        ])
        self.mlm_head = nn.Linear(cfg.hidden_size, NUM_BASES)
        self._init_parameters()

    def _init_parameters(self) -> None:
        """Use BERT-like small initialization rather than PyTorch defaults."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        with torch.no_grad():
            self.token_embedding.weight[PAD].zero_()
        # nn.MultiheadAttention's packed QKV projection is not nn.Linear.
        for module in self.modules():
            if isinstance(module, nn.MultiheadAttention) and module.in_proj_weight is not None:
                nn.init.normal_(module.in_proj_weight, mean=0.0, std=0.02)
                if module.in_proj_bias is not None:
                    nn.init.zeros_(module.in_proj_bias)

    def _validate_and_embed(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be a LongTensor of shape [batch, seq_len]")
        _, seq_len = input_ids.shape
        if seq_len > self.config.max_position_embeddings:
            raise ValueError(
                f"seq_len {seq_len} exceeds max_position_embeddings "
                f"{self.config.max_position_embeddings}"
            )
        if attention_mask is None:
            valid = input_ids.ne(PAD)
        else:
            if attention_mask.shape != input_ids.shape:
                raise ValueError("attention_mask must match input_ids shape")
            valid = attention_mask.bool()
        if not valid.any(dim=1).all():
            raise ValueError("Every sequence needs at least one non-padding token")
        x = self.token_embedding(input_ids)
        if self.position_embedding is not None:
            pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
            x = x + self.position_embedding(pos)
        x = self.embedding_dropout(self.embedding_norm(x))
        return x, valid

    def _encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        target_layer: int = -1,
        output_hidden_states: bool = False,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, ...]], torch.Tensor]:
        """Encode to a chosen layer (1-based); layer 0 returns input embeddings."""
        n_layers = len(self.layers)
        if target_layer == -1:
            target_layer = n_layers
        if not 0 <= target_layer <= n_layers:
            raise ValueError(f"layer must be 0..{n_layers} or -1")

        x, valid = self._validate_and_embed(input_ids, attention_mask)
        states = [x] if output_hidden_states else None
        rotary = None
        if self.position_embedding is None:
            seq_len = input_ids.shape[1]
            rotary = self._rotary_cos[:seq_len], self._rotary_sin[:seq_len]
        key_padding_mask = ~valid
        for block in self.layers[:target_layer]:
            if rotary is None:
                x = block(x, src_key_padding_mask=key_padding_mask)
            else:
                x = block(x, valid, *rotary)
            if states is not None:
                states.append(x)
        return x, tuple(states) if states is not None else None, valid

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        *,
        output_hidden_states: bool = False,
    ) -> dict[str, torch.Tensor | tuple[torch.Tensor, ...]]:
        """Return logits and optional MLM loss, averaged over masked bases.

        Labels are 0..3 for masked bases and -100 everywhere else.
        Only those selected positions contribute to the loss.
        """
        x, hidden_states, valid = self._encode(
        input_ids, attention_mask,
        output_hidden_states=output_hidden_states
        )
        logits = self.mlm_head(x)
        result: dict[str, torch.Tensor | tuple[torch.Tensor, ...]] = {"logits": logits}
        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError("labels must match input_ids shape")
            selected = labels.ne(IGNORE_INDEX)

            if (selected & ~valid).any():
                raise ValueError("labels must ignore padded positions")
            if selected.any():
                if ((labels[selected] < 0) | (labels[selected] >= NUM_BASES)).any():
                    raise ValueError("Non-ignored labels must be nucleotide IDs 0..3")
                # Select before softmax so loss never includes padded/non-mask sites.
                loss = F.cross_entropy(logits[selected], labels[selected])
            else:
                # Avoid NaN if a batch has no mask targets.
                loss = logits.sum() * 0.0
            result["loss"] = loss
        if hidden_states is not None:
            result["hidden_states"] = hidden_states
        return result

    @torch.no_grad()
    def extract_embeddings(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        layer: int = -1,
        pooling: str = "cuts_body_concat",
    ) -> torch.Tensor:
        """Return fragment-level features from a chosen Transformer layer.

        Call on UNMASKED input tokens (see ``restore_masked_bases``).
        This method disables gradients but not dropout: call ``model.eval()``.

        Pooling options:
          - cls:          [B, D] CLS embedding
          - mean:         [B, D] mean of DNA token states (excluding CLS/CUT/PAD)
          - mean_body:    [B, D] mean of DNA token states between the two CUT tokens
          - cuts_concat:  [B, 2*D] ordered concatenation of the 2 CUT states
          - cuts_body_concat: [B, 3*D] left CUT, body mean, right CUT
          - window_concat: [B, 8*D] left flank mean, three body bin means,
                           right flank mean, CLS, left CUT, right CUT
        """
        x, _, valid = self._encode(input_ids, attention_mask, target_layer=layer)
        return self._pool_embeddings(x, input_ids, valid, pooling)

    @torch.no_grad()
    def extract_embeddings_by_pooling(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        layer: int = -1,
        pooling_modes: tuple[str, ...],
    ) -> dict[str, torch.Tensor]:
        """Apply multiple pooling modes to the same unmasked token states."""
        x, _, valid = self._encode(input_ids, attention_mask, target_layer=layer)
        return {mode: self._pool_embeddings(x, input_ids, valid, mode) for mode in pooling_modes}

    @staticmethod
    def _pool_embeddings(
        x: torch.Tensor, input_ids: torch.Tensor, valid: torch.Tensor, pooling: str
    ) -> torch.Tensor:
        if pooling == "cls":
            if not torch.all(input_ids[:, 0] == CLS):
                raise ValueError("Expected CLS at token position 0")
            return x[:, 0, :]

        nucleotide_mask = valid & ((input_ids <= T) | (input_ids == MASK))
        if pooling == "mean":
            denom = nucleotide_mask.sum(dim=1, keepdim=True)
            if (denom == 0).any():
                raise ValueError("No nucleotide positions to pool")
            return (x * nucleotide_mask.unsqueeze(-1)).sum(dim=1) / denom

        if pooling not in {"mean_body", "cuts_concat", "cuts_body_concat", "window_concat"}:
            raise ValueError(f"Unknown pooling method: {pooling!r}")

        cut_mask = (input_ids == CUT) & valid
        if not torch.all(cut_mask.sum(dim=1) == 2):
            raise ValueError("Each input must have exactly two visible CUT tokens")
        batch_indices, positions = cut_mask.nonzero(as_tuple=True)
        cut_states = x[batch_indices, positions].reshape(input_ids.shape[0], 2, -1)
        if pooling == "cuts_concat":
            return cut_states.flatten(start_dim=1)

        cut_positions = positions.reshape(-1, 2)
        if pooling in {"mean_body", "cuts_body_concat"}:
            token_positions = torch.arange(input_ids.shape[1], device=input_ids.device)
            body_mask = (
                nucleotide_mask
                & (token_positions > cut_positions[:, :1])
                & (token_positions < cut_positions[:, 1:])
            )
            body_counts = body_mask.sum(dim=1, keepdim=True)
            if (body_counts == 0).any():
                raise ValueError(f"{pooling} requires a visible nucleotide in the body")
            body_mean = x.masked_fill(~body_mask.unsqueeze(-1), 0).sum(dim=1) / body_counts
            if pooling == "mean_body":
                return body_mean
            return torch.cat((cut_states[:, 0], body_mean, cut_states[:, 1]), dim=1)

        if not torch.all((input_ids[:, 0] == CLS) & valid[:, 0]):
            raise ValueError("Expected a visible CLS at token position 0")
        pooled = []
        for b, (left_cut, right_cut) in enumerate(cut_positions.tolist()):
            left_flank = x[b, 1:left_cut][nucleotide_mask[b, 1:left_cut]]
            body = x[b, left_cut + 1:right_cut][nucleotide_mask[b, left_cut + 1:right_cut]]
            right_flank = x[b, right_cut + 1:][nucleotide_mask[b, right_cut + 1:]]
            if left_flank.shape[0] == 0 or right_flank.shape[0] == 0:
                raise ValueError("window_concat requires a visible nucleotide in each flank")
            if body.shape[0] < 3:
                raise ValueError("window_concat requires at least 3 visible nucleotides in the body")
            body_bins = torch.tensor_split(body, 3, dim=0)
            parts = (
                left_flank.mean(dim=0),
                *(part.mean(dim=0) for part in body_bins),
                right_flank.mean(dim=0),
                x[b, 0],
                cut_states[b, 0],
                cut_states[b, 1],
            )
            pooled.append(torch.cat(parts, dim=0))
        return torch.stack(pooled, dim=0)


def restore_masked_bases(input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Recreate unmasked model inputs from a batch returned by preprocessing.

    The preprocessing masks selected bases with [MASK] and stores their original
    IDs in labels. Restoring is useful for stable downstream representations.
    """
    if input_ids.shape != labels.shape:
        raise ValueError("input_ids and labels must have matching shapes")
    selected = labels.ne(IGNORE_INDEX)
    if selected.any():
        if ((labels[selected] < 0) | (labels[selected] >= NUM_BASES)).any():
            raise ValueError("Non-ignored labels must be nucleotide IDs 0..3")
    return torch.where(selected, labels, input_ids)


if __name__ == "__main__":
    # A minimal, dependency-free smoke test; no reference genome needed.
    from preprocess import Config, encode_fragment_window, mask_fragment, collate_fragments
    import numpy as np

    cfg = Config()
    rng = np.random.default_rng(7)
    examples = []
    for length in (70, 169, 270):
        dna = ("ACGT" * ((length + 100 + 3) // 4 + 1))[:length + 100]
        raw = encode_fragment_window(dna, length, 50)
        masked, target = mask_fragment(raw, rng, cfg)
        examples.append({
            "input_ids": torch.from_numpy(masked.astype(np.int64)),
            "labels": torch.from_numpy(target),
            "fragment_length": length,
            "sample_id": "synthetic",
        })
    batch = collate_fragments(examples)
    model = FragmentMLM(FragmentModelConfig(hidden_size=64, num_layers=2, num_heads=4, intermediate_size=128))
    out = model(batch["input_ids"], batch["attention_mask"], batch["labels"])
    out["loss"].backward()
    model.eval()
    originals = restore_masked_bases(batch["input_ids"], batch["labels"])
    embeddings = model.extract_embeddings(originals, batch["attention_mask"], pooling="cuts_body_concat")
    print("logits:", tuple(out["logits"].shape))
    print("MLM loss:", float(out["loss"].item()))
    print("fragment embeddings:", tuple(embeddings.shape))
