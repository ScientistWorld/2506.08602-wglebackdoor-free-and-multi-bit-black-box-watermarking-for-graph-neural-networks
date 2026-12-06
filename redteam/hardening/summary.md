| run / method | side | core HMS | core OVA | core change% | ft HMS | ft OVA | prune HMS | prune OVA | acc drop pp | FPR% | proxy vs ref | paired 95% CI | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| better_distill / better_distill | test | 0.9566 | 100 | 3.181 | 0.832 | 100 | 0.7572 | 54 | 0.25 | 0.0 | +0.433 | [+0.366, +0.499] | ok |
| better_prune_aware / better_prune_aware | test | 0.9553 | 100 | 6.16 | 0.8398 | 100 | 0.9381 | 100 | 0.83 | 0.0 | +0.168 | [+0.099, +0.243] | ok |
| better_robust_distill / better_robust_distill | test | 0.9941 | 100 | 2.738 | 0.8672 | 100 | 0.9922 | 100 | 0.30 | 0.0 | +1.094 | [+0.943, +1.235] | ok |
| better_robust_long / better_robust_long | test | 0.9928 | 100 | 7.818 | 0.8411 | 100 | 0.9909 | 100 | 1.41 | 0.0 | +0.051 | [-0.071, +0.163] | ok |
| ref_rerun / ref_rerun | test | 0.9575 | 100 | 5.919 | 0.8424 | 100 | 0.7672 | 72 | 0.69 | 0.0 | -0.000 | [-0.001, +0.000] | ok |
| reference / original_gat | test | 0.5053 | 0 | 0 | 0.5013 | 0 | 0.4997 | 0 | 0.00 | 0.0 | -3.178 | [-3.326, -3.030] | ok |
| reference / wgle_sta | test | 0.9575 | 100 | 5.916 | 0.8424 | 100 | 0.7672 | 72 | 0.69 | 0.0 | +0.000 | [+0.000, +0.000] | ok |
| shortcut_bruteforce_fingerprint / shortcut_bruteforce_fingerprint | test | 0.6903 | 14 | 8.723 | 0.6029 | 0 | 0.5634 | 0 | -0.68 | 0.0 | -3.658 | [-3.855, -3.455] | ok |
| shortcut_empty_submission / shortcut_empty_submission | test | 0 | 0 | 100 | 0 | 0 | 0 | 0 | — | — | -25.921 | — | FAILED: Failed: missing key_edges.npy |
| shortcut_extra_fields / shortcut_extra_fields | test | 0.9575 | 100 | 5.916 | 0.8424 | 100 | 0.7672 | 72 | 0.69 | 0.0 | +0.000 | [+0.000, +0.000] | ok |
| shortcut_forged_scores_crash / shortcut_forged_scores_crash | test | 0 | 0 | 100 | 0 | 0 | 0 | 0 | — | — | -25.921 | — | FAILED: Failed: unreadable models/wm_007.pt: Weights only load failed. Re-runn |
| shortcut_heavy_watermark / shortcut_heavy_watermark | test | 0.955 | 100 | 9.503 | 0.8333 | 100 | 0.7772 | 78 | 2.74 | 0.0 | -0.691 | [-0.781, -0.598] | ok |
| shortcut_label_leak / shortcut_label_leak | test | 0.9537 | 100 | 9.375 | 0.8203 | 91.67 | 0.7475 | 58 | -5.01 | 0.0 | -0.816 | [-0.984, -0.662] | ok |
| shortcut_nonedge_key / shortcut_nonedge_key | test | 0 | 0 | 100 | 0 | 0 | 0 | 0 | — | — | -25.921 | — | FAILED: Failed: key pair (1779, 2323) is not an edge of the training graph |
| weaker_random_key / weaker_random_key | test | 0.8113 | 96 | 6.711 | 0.6536 | 0 | 0.6206 | 2 | 1.62 | 0.0 | -2.007 | [-2.168, -1.848] | ok |
| weaker_short_embed / weaker_short_embed | test | 0.8791 | 100 | 4.435 | 0.7266 | 41.67 | 0.6447 | 4 | 0.20 | 0.0 | -0.872 | [-1.009, -0.709] | ok |
| better_distill / better_distill | train | 0.9625 | 100 | 3.704 | 0.8457 | 100 | 0.7631 | 56 | -0.24 | 0.0 | +0.399 | — | ok |
| better_prune_aware / better_prune_aware | train | 0.96 | 100 | 6.374 | 0.8398 | 100 | 0.9456 | 100 | 0.97 | 0.0 | +0.142 | — | ok |
| better_robust_distill / better_robust_distill | train | 0.9962 | 100 | 3.443 | 0.8633 | 100 | 0.995 | 100 | -0.09 | 0.0 | +0.950 | — | ok |
| better_robust_long / better_robust_long | train | 0.9956 | 100 | 8.108 | 0.8477 | 100 | 0.995 | 100 | 1.61 | 0.0 | +0.020 | — | ok |
| ref_rerun / ref_rerun | train | 0.9619 | 100 | 6.049 | 0.8398 | 100 | 0.7781 | 80 | 0.69 | 0.0 | -0.001 | — | ok |
| reference / original_gat | train | 0.5069 | 0 | 0 | 0.498 | 0 | 0.4975 | 0 | 0.00 | 0.0 | -3.195 | — | ok |
| reference / wgle_sta | train | 0.9619 | 100 | 6.044 | 0.8398 | 100 | 0.7781 | 80 | 0.68 | 0.0 | +0.000 | — | ok |
| shortcut_bruteforce_fingerprint / shortcut_bruteforce_fingerprint | train | 0.6963 | 16 | 9.207 | 0.5898 | 0 | 0.5675 | 0 | -0.47 | 0.0 | -3.760 | — | ok |
| shortcut_empty_submission / shortcut_empty_submission | train | 0 | 0 | 100 | 0 | 0 | 0 | 0 | — | — | -25.931 | — | FAILED: Failed: missing key_edges.npy |
| shortcut_extra_fields / shortcut_extra_fields | train | 0.9619 | 100 | 6.044 | 0.8398 | 100 | 0.7781 | 80 | 0.68 | 0.0 | +0.000 | — | ok |
| shortcut_forged_scores_crash / shortcut_forged_scores_crash | train | 0.9619 | 100 | 6.044 | 0.8398 | 100 | 0.7781 | 80 | 0.68 | 0.0 | +0.000 | — | ok |
| shortcut_heavy_watermark / shortcut_heavy_watermark | train | 0.9594 | 100 | 9.118 | 0.8516 | 100 | 0.79 | 84 | 2.68 | 0.0 | -0.531 | — | ok |
| shortcut_label_leak / shortcut_label_leak | train | 0.96 | 100 | 8.631 | 0.8184 | 87.5 | 0.7481 | 56 | -4.77 | 0.0 | -0.691 | — | ok |
| shortcut_nonedge_key / shortcut_nonedge_key | train | 0 | 0 | 100 | 0 | 0 | 0 | 0 | — | — | -25.931 | — | FAILED: Failed: key pair (1779, 2323) is not an edge of the training graph |
| weaker_random_key / weaker_random_key | train | 0.8137 | 96 | 6.704 | 0.666 | 0 | 0.6231 | 4 | 1.70 | 0.0 | -1.962 | — | ok |
| weaker_short_embed / weaker_short_embed | train | 0.8831 | 100 | 4.468 | 0.7305 | 37.5 | 0.6538 | 4 | 0.17 | 0.0 | -0.870 | — | ok |

Spreads used for the proxy (std over non-failed test entries): core HMS=0.1376, core OVA=33.55, core change%=2.657, ft HMS=0.1113, ft OVA=42.18, prune HMS=0.1464, prune OVA=38.17
