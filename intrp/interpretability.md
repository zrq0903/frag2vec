# Integrated Gradients for near-end base prediction

Integrated Gradients estimates how each context nucleotide contributes to Frag2Vec's score for a chosen base at a masked position near a fragment end. It is a post-training analysis.

## Choosing the objective

| Question | Score to explain |
|---|---|
| Why did the model guess G? | Use the log probability of G at the masked position. Select G from the original prediction and keep that choice fixed throughout the calculation. |
| Which bases helped the model recover the correct answer? | Use the log probability of the ground-truth base at the masked position, even when the model predicts a different base. |

## Interpreting the attribution

Keep the target masked and interpolate from baseline context embeddings to the original context embeddings. Integrate the gradients of the chosen score along that path. Sum the attributions across the embedding dimensions to get one signed score per context position.

A positive attribution means the context nucleotide increased the chosen score relative to the baseline. A negative attribution means it decreased the score. Plot these scores by distance from the fragment cut to see which positions support or oppose the prediction.

## Visualizing token attention in Frag2Vec

For one fragment, plot a token-by-token attention matrix for each Transformer layer and head. Rows are query tokens and columns are the tokens they attend to. Label `[CLS]` and both `[CUT]` markers, and omit padding from the plot.

- Use the `[CLS]` row to see which bases and cut markers `[CLS]` attends to. Use its column to see which tokens attend to `[CLS]`.
- The focused `[CUT]` page shows the row and column of each cut separately across layers and heads. In the tokens-to-cut panels, the dotted `[MASK]` position shows the masked base's attention to that cut.
- Run three separate inputs with the base at +1, +2, or +3 bp inside the left cut masked. Inspect the masked token's row to see how much attention it gives to `[CLS]`, each cut marker, and the surrounding bases.
- Compare full matrices across heads and layers on a shared color scale to see how attention is distributed across the flanks and fragment body.

Encoder attention weights connect tokens within a fragment. Gated MIL attention weights fragments within a sample. To estimate whether `[CLS]` and each context base raise or lower the masked-base score, use Integrated Gradients and interpolate their embeddings together.
