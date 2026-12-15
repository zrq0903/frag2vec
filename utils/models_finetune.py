"""Stage-two fragment reconstruction from a trainable [CLS] embedding.

Pass the input_ids, attention_mask and labels from collate_fragments. The
encoder uses the batch's stage-one mask and the decoder samples its own mask.
For downstream embeddings, use model.encoder.extract_embeddings with unmasked
inputs and pooling="cls".
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .models import (
        CLS, CUT, IGNORE_INDEX, MASK, NUM_BASES, PAD,
        FragmentMLM, FragmentModelConfig, restore_masked_bases,
    )
else:
    from models import (
        CLS, CUT, IGNORE_INDEX, MASK, NUM_BASES, PAD,
        FragmentMLM, FragmentModelConfig, restore_masked_bases,
    )


class FragmentFinetune(nn.Module):
    """Keep the encoder MLM head and reconstruct bases with a one-layer decoder."""

    def __init__(self, encoder: FragmentMLM, *, encoder_loss_weight: float = 1.0):
        super().__init__()
        if not math.isfinite(encoder_loss_weight) or encoder_loss_weight < 0:
            raise ValueError("encoder_loss_weight must be finite and nonnegative")
        self.encoder = encoder
        self.encoder_loss_weight = encoder_loss_weight
        cfg = encoder.config
        self.decoder_token_embedding = nn.Embedding(
            cfg.vocab_size, cfg.hidden_size, padding_idx=PAD,
        )
        self.decoder_position_embedding = nn.Embedding(
            cfg.max_position_embeddings, cfg.hidden_size,
        )
        # Reconstruction is bidirectional self-attention over [CLS] and the
        # corrupted decoder sequence, with no cross-attention to encoder states.
        self.decoder = nn.TransformerEncoderLayer(
            d_model=cfg.hidden_size,
            nhead=cfg.num_heads,
            dim_feedforward=cfg.intermediate_size,
            dropout=cfg.dropout,
            activation="gelu",
            layer_norm_eps=cfg.layer_norm_eps,
            batch_first=True,
        )
        self.decoder_head = nn.Linear(cfg.hidden_size, NUM_BASES)

    @classmethod
    def from_stage_one_checkpoint(
        cls, checkpoint_path: str | Path, *, encoder_loss_weight: float = 1.0,
    ) -> FragmentFinetune:
        """Load a trusted local train_base.py checkpoint on CPU."""
        # Stage-one checkpoints also carry NumPy RNG state.
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        encoder = FragmentMLM(FragmentModelConfig(**checkpoint["model_config"]))
        encoder.load_state_dict(checkpoint["model"])
        return cls(encoder, encoder_loss_weight=encoder_loss_weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        labels: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return decoder logits and labels, both losses, and the [CLS] embedding.

        The input and labels use the stage-one convention: [MASK] at selected
        bases, with the original base in labels and IGNORE_INDEX elsewhere.
        An optional generator on the input device controls the decoder mask.
        """
        if input_ids.ndim != 2 or not all(input_ids.shape) or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be a nonempty [batch, seq_len] LongTensor")
        if labels.dtype != torch.long or labels.shape != input_ids.shape:
            raise ValueError("labels must be a LongTensor with the shape of input_ids")
        if attention_mask is not None and attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must match input_ids shape")
        valid = input_ids.ne(PAD) if attention_mask is None else attention_mask.bool()
        if not (valid[:, 0] & input_ids[:, 0].eq(CLS)).all():
            raise ValueError("Each input must start with a visible CLS token")
        if not torch.equal(labels.ne(IGNORE_INDEX), valid & input_ids.eq(MASK)):
            raise ValueError("labels must target exactly the visible MASK tokens")

        original_ids = restore_masked_bases(input_ids, labels)
        cut_mask = valid & original_ids.eq(CUT)
        if not cut_mask.sum(dim=1).eq(2).all():
            raise ValueError("Each input must have exactly two visible CUT tokens")
        cut_positions = cut_mask.nonzero()[:, 1].reshape(-1, 2)
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        near_cut = (positions - cut_positions.unsqueeze(-1)).abs().le(10).any(dim=1)
        mask_probability = torch.where(near_cut, 0.50, 0.30)
        draws = torch.rand(input_ids.shape, device=input_ids.device, generator=generator)
        selected = valid & original_ids.lt(NUM_BASES) & draws.lt(mask_probability)
        decoder_ids = original_ids.masked_fill(selected, MASK)
        decoder_labels = original_ids.masked_fill(~selected, IGNORE_INDEX)

        encoded = self.encoder(input_ids, valid, labels, output_hidden_states=True)
        cls_embedding = encoded["hidden_states"][-1][:, 0]
        tokens = self.decoder_token_embedding(decoder_ids[:, 1:])
        decoder_input = torch.cat((cls_embedding.unsqueeze(1), tokens), dim=1)
        decoder_input = decoder_input + self.decoder_position_embedding(positions)
        decoded = self.decoder(decoder_input, src_key_padding_mask=~valid)
        logits = self.decoder_head(decoded)

        # Summing before dividing gives a differentiable zero for an empty mask.
        decoder_loss = F.cross_entropy(
            logits.flatten(0, 1), decoder_labels.flatten(),
            ignore_index=IGNORE_INDEX, reduction="sum",
        ) / selected.sum().clamp_min(1)
        encoder_loss = encoded["loss"]
        return {
            "loss": decoder_loss + self.encoder_loss_weight * encoder_loss,
            "encoder_loss": encoder_loss,
            "decoder_loss": decoder_loss,
            "logits": logits,
            "decoder_labels": decoder_labels,
            "decoder_near_cut": near_cut,
            "cls_embedding": cls_embedding,
        }
