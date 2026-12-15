# Fragment pooling for cancer classification

Mean pooling and gated attention share the frozen Frag2Vec encoder, the FinaleDB `base_model_split` train/validation split, and the same sample bags of up to 100,000 fragments. Both evaluate `cuts_body_concat`, `window_concat`, and two length and 4-mer baselines. The first baseline uses motifs at both fragment ends. The second also uses the adjacent 4-mers in both flanks.

| Task | Positive samples | Negative samples |
| --- | --- | --- |
| A | All eligible cancers | Healthy controls |
| B | One cancer type | Healthy controls |
| C | One cancer type | All other eligible cancers |

Tasks B and C fit a separate binary classifier for each cancer type in the cohort. Both scripts default to all three tasks and report validation ROC AUC. If either split lacks a positive or negative class for a target, its AUC is reported as `N/A`.

Mean pooling fits a standardized elastic-net classifier to pooled sample vectors. Gated MIL standardizes fragment features using training fragments, applies a configurable projection with layer normalization, and rescales the attention-weighted vector by the square root of its effective sample size. Each classifier draws class-balanced training bags with replacement. Repeated draws contribute their multiplicity while sharing bag extraction within an epoch. The learning rate uses warmup, a plateau, and cosine decay. Early stopping monitors smoothed validation AUC per classifier. Checkpoints record each classifier’s best validation epoch, so the reported gated AUCs are model-selection metrics on this split.

Use `--epochs` to cap a gated run, `--output` to choose its checkpoint path, and `--bag-cache` to reuse frozen fragment features across epochs or runs. The cache is optional and can require terabytes at the full cohort size. Without it, the training statistics pass and each epoch extract the fragment embeddings again.
