"""Baseline `original_gat`: no watermark at all.

Every one of the 50 protected-model slots receives the unmodified original model, and the key is
the same training-graph edge set the reference method selects. This is the floor of the
benchmark: it keeps fidelity perfect but carries no identifier (HMS ~ chance, OVA 0).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.wgle_sta_cora import load_inputs, prepare_output, save_model, select_key_sta  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default=str(ROOT / "outputs" / "original_gat"))
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inp = load_inputs(device)
    n_models, n_bits = inp["watermarks"].shape
    key = select_key_sta(inp["original"], inp["x"], inp["edge_index"], inp["y"], inp["train_mask"], n_bits)
    out_dir = Path(args.output_dir)
    models_dir = prepare_output(out_dir)
    np.save(out_dir / "key_edges.npy", key.detach().cpu().numpy().astype(np.int64))
    for i in range(n_models):
        save_model(inp["original"], models_dir / f"wm_{i:03d}.pt")
    (out_dir / "method_log.json").write_text(json.dumps({"baseline": "no watermark", "models": n_models}))
    print(f"[original_gat] wrote {n_models} unmodified copies of the original to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
