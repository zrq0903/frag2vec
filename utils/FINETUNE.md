#2-nd stage finetuning
#1 1-layer transformer decoder
based on learned model, use a retroMAE-like model
decoder(cls, masked tokens) -> reconstruction
mask ratio: 50% for +- 10bp near bps , 30% for other bps

## Stage-two loss

`L_total = L_decoder + λ * L_encoder`

- `L_decoder` is mean cross-entropy over bases masked in the decoder input.
- `L_encoder` is the stage-one masked language modeling loss, averaged over bases masked in a separately sampled encoder input.
- Start with `λ = 1.0`. Use `λ = 0` for the decoder-loss-only comparison.

Keep the encoder trainable in both runs so the decoder loss backpropagates through `[CLS]`.
