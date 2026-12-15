Implement a minimal, interpretable proof of concept for pan-cancer detection using fragmentomics. Each plasma sample is an unordered collection of cfDNA fragments, represented only by fragment length and one 4-mer end motif. Learn one unit-length projection direction in the fragment-feature space, compare the sample's one-dimensional projected-score distribution to a healthy training reference using Wasserstein-1 distance, and use that deviation to predict healthy versus cancer at the sample level.

input: length + end + cleavage, window_concat

Learn one direction
loss : binary cross-entropy at the sample level
and output the hyperplane after training