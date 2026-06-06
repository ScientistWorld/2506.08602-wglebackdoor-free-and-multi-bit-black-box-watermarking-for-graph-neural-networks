# Paper's Method

## Key Contribution

WGLE is a black-box GNN watermarking method that encodes a multi-bit identifier in relationships between connected node predictions rather than in a backdoor misclassification behavior.

## Approach

For each edge, WGLE computes Layer-wise Distance Difference on an Edge (LDDE): cosine similarity between transformed posterior prediction vectors minus cosine similarity between node feature vectors. In the training-graph-available setting, it selects edges that connect nodes with different labels and whose original LDDE values are closest to zero. A random bit string is embedded by fine-tuning the original GNN with the normal cross-entropy task loss plus a binary cross-entropy loss that pushes selected LDDE signs positive for bit 1 and negative for bit 0. Verification queries the suspect model on the trigger graph, recomputes selected-edge LDDE signs, and compares the extracted bit string to registered watermarks with Hamming similarity.

## Main Claims

The primary claim is that WGLE verifies ownership with high OVA and zero FPR while preserving node-classification accuracy. Secondary claims are that the watermark is backdoor-free, supports multi-bit identifiers with one trigger graph, and is robust to several post-processing attacks.
