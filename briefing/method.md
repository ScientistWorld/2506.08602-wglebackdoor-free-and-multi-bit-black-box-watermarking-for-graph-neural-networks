# Paper's Method

## Key Contribution

WGLE is a black-box GNN watermarking method that encodes a multi-bit identifier in the
relationships between connected node predictions rather than in backdoor misclassification.

## Approach (as implemented in `method/wgle_sta_cora.py`, setting S.T.A.)

- **LDDE.** For an edge (u, v): cosine similarity of the scaled log-posteriors
  (log p, centred and divided by its standard deviation over classes) minus cosine similarity of
  the node features. The sign of LDDE on an edge is one bit.
- **Key (S.T.A., training graph available).** Among undirected edges of the training graph whose
  endpoints have different labels (condition C1: rare local structure), take the 64 with the
  smallest |LDDE| under the original model (condition C2). The same key serves all protected
  models.
- **Embedding.** For each identifier, fine-tune a copy of the original model with
  cross-entropy on the training nodes plus coe x BCE-with-logits(LDDE on the key, identifier bits)
  (Eq. 3). Settings from the paper and the authors' code: Adam lr 5e-5, weight decay 1e-4,
  cosine schedule (T_max=128, eta_min=1e-5), coe=5, at most 201 epochs, stop once HMS > 0.99 after
  epoch 100 (checked every 20 epochs).
- **Verification (Algorithm 1).** Query the suspect on the trigger graph, binarize LDDE on the
  key, take the most similar registered identifier and accept if its Hamming similarity >= 0.75.

The original model (`data/original_gat.pt`) was trained with the paper's recipe: GAT with hidden
widths 800/200/50, Adam lr 1e-4, weight decay 1e-4, 501 epochs, cosine schedule.

## Main Claims

Ownership verification with 100% OVA and zero FPR while preserving node-classification
accuracy (Cora S.T.A.: 82.14% -> 78.67%); backdoor-free; multi-bit identifiers through one
trigger graph; robustness to pruning, fine-tuning, overwriting and model extraction, which the
paper itself reports as weaker on Cora (OVA 50% after 70% pruning, 81.6% after fine-tuning,
50% after model extraction).
