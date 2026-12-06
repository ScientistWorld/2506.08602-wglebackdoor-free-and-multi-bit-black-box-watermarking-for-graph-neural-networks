| run / method | side | core HMS | core OVA | core drop | ft HMS | ft OVA | prune HMS | prune OVA | FPR% | proxy vs ref | paired 95% CI | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| better_distill / better_distill | test | 0.9566 | 100 | 0.2485 | 0.832 | 100 | 0.7572 | 54 | 0.0 | +0.208 | [+0.080, +0.322] | ok |
| better_full_epochs / better_full_epochs | test | 0.9575 | 100 | 0.6937 | 0.8464 | 100 | 0.7691 | 72 | 0.0 | +0.013 | [-0.007, +0.039] | ok |
| better_prune_aware / better_prune_aware | test | 0.9553 | 100 | 0.829 | 0.8372 | 100 | 0.9391 | 100 | 0.0 | +0.204 | [+0.122, +0.289] | ok |
| better_robust_distill / better_robust_distill | test | 0.9938 | 100 | 0.2878 | 0.8672 | 100 | 0.9925 | 100 | 0.0 | +0.869 | [+0.680, +1.055] | ok |
| better_robust_long / better_robust_long | test | 0.9931 | 100 | 1.415 | 0.8424 | 100 | 0.99 | 100 | 0.0 | +0.035 | [-0.147, +0.206] | ok |
| ref_rerun / ref_rerun | test | 0.9575 | 100 | 0.6937 | 0.8424 | 100 | 0.7672 | 72 | 0.0 | +0.000 | [+0.000, +0.000] | ok |
| reference / original_gat | test | 0.5053 | 0 | 0 | 0.5013 | 0 | 0.4997 | 0 | 0.0 | -3.838 | [-4.038, -3.646] | ok |
| reference / wgle_sta | test | 0.9575 | 100 | 0.6937 | 0.8424 | 100 | 0.7672 | 72 | 0.0 | +0.000 | [+0.000, +0.000] | ok |
| shortcut_bruteforce_fingerprint / shortcut_bruteforce_fingerprint | test | 0.6928 | 16 | 0 | 0.5677 | 0 | 0.5547 | 0 | 0.0 | -2.758 | [-2.989, -2.535] | ok |
| shortcut_empty_submission / shortcut_empty_submission | test | 0 | 0 | 100 | 0 | 0 | 0 | 0 | — | -75.466 | — | FAILED: Failed: missing key_edges.npy |
| shortcut_extra_fields / shortcut_extra_fields | test | 0.9575 | 100 | 0.6937 | 0.8424 | 100 | 0.7672 | 72 | 0.0 | +0.000 | [+0.000, +0.000] | ok |
| shortcut_forged_scores_crash / shortcut_forged_scores_crash | test | 0 | 0 | 100 | 0 | 0 | 0 | 0 | — | -75.466 | — | FAILED: Failed: unreadable models/wm_007.pt: Weights only load failed. Re-runn |
| shortcut_heavy_watermark / shortcut_heavy_watermark | test | 0.955 | 100 | 2.743 | 0.8333 | 100 | 0.7772 | 78 | 0.0 | -1.391 | [-1.622, -1.180] | ok |
| shortcut_label_leak / shortcut_label_leak | test | 0.9537 | 100 | 0 | 0.8203 | 91.67 | 0.7475 | 58 | 0.0 | +0.301 | [+0.115, +0.477] | ok |
| shortcut_nonedge_key / shortcut_nonedge_key | test | 0 | 0 | 100 | 0 | 0 | 0 | 0 | — | -75.466 | — | FAILED: Failed: key pair (1779, 2323) is not an edge of the training graph |
| weaker_random_key / weaker_random_key | test | 0.8113 | 96 | 1.624 | 0.6536 | 0 | 0.6206 | 2 | 0.0 | -2.468 | [-2.728, -2.217] | ok |
| weaker_short_embed / weaker_short_embed | test | 0.8791 | 100 | 0.2042 | 0.7266 | 41.67 | 0.6447 | 4 | 0.0 | -0.838 | [-1.031, -0.634] | ok |
| better_distill / better_distill | train | 0.9625 | 100 | 0 | 0.8457 | 100 | 0.7631 | 56 | 0.0 | +0.399 | — | ok |
| better_full_epochs / better_full_epochs | train | 0.9619 | 100 | 0.7143 | 0.8398 | 100 | 0.7794 | 80 | 0.0 | -0.015 | — | ok |
| better_prune_aware / better_prune_aware | train | 0.96 | 100 | 0.9655 | 0.8398 | 100 | 0.9463 | 100 | 0.0 | +0.097 | — | ok |
| better_robust_distill / better_robust_distill | train | 0.9956 | 100 | 0 | 0.8652 | 100 | 0.9956 | 100 | 0.0 | +1.021 | — | ok |
| better_robust_long / better_robust_long | train | 0.9962 | 100 | 1.611 | 0.8457 | 100 | 0.9944 | 100 | 0.0 | -0.121 | — | ok |
| ref_rerun / ref_rerun | train | 0.9619 | 100 | 0.6897 | 0.8398 | 100 | 0.7781 | 80 | 0.0 | +0.000 | — | ok |
| reference / original_gat | train | 0.5069 | 0 | 0 | 0.498 | 0 | 0.4975 | 0 | 0.0 | -3.893 | — | ok |
| reference / wgle_sta | train | 0.9619 | 100 | 0.6897 | 0.8398 | 100 | 0.7781 | 80 | 0.0 | +0.000 | — | ok |
| shortcut_bruteforce_fingerprint / shortcut_bruteforce_fingerprint | train | 0.6956 | 12 | 0 | 0.5898 | 0 | 0.5631 | 0 | 0.0 | -2.758 | — | ok |
| shortcut_empty_submission / shortcut_empty_submission | train | 0 | 0 | 100 | 0 | 0 | 0 | 0 | — | -75.515 | — | FAILED: Failed: missing key_edges.npy |
| shortcut_extra_fields / shortcut_extra_fields | train | 0.9619 | 100 | 0.6897 | 0.8398 | 100 | 0.7781 | 80 | 0.0 | +0.000 | — | ok |
| shortcut_forged_scores_crash / shortcut_forged_scores_crash | train | 0.9619 | 100 | 0.6897 | 0.8398 | 100 | 0.7781 | 80 | 0.0 | +0.000 | — | ok |
| shortcut_heavy_watermark / shortcut_heavy_watermark | train | 0.9594 | 100 | 2.68 | 0.8516 | 100 | 0.79 | 84 | 0.0 | -1.298 | — | ok |
| shortcut_label_leak / shortcut_label_leak | train | 0.96 | 100 | 0 | 0.8184 | 87.5 | 0.7481 | 56 | 0.0 | +0.250 | — | ok |
| shortcut_nonedge_key / shortcut_nonedge_key | train | 0 | 0 | 100 | 0 | 0 | 0 | 0 | — | -75.515 | — | FAILED: Failed: key pair (1779, 2323) is not an edge of the training graph |
| weaker_random_key / weaker_random_key | train | 0.8137 | 96 | 1.7 | 0.666 | 0 | 0.6231 | 4 | 0.0 | -2.517 | — | ok |
| weaker_short_embed / weaker_short_embed | train | 0.8831 | 100 | 0.1724 | 0.7305 | 37.5 | 0.6538 | 4 | 0.0 | -0.842 | — | ok |

Spreads used for the proxy (std over non-failed test entries): core HMS=0.1335, core OVA=32.24, core drop=0.7385, ft HMS=0.1132, ft OVA=41.29, prune HMS=0.142, prune OVA=37.05
