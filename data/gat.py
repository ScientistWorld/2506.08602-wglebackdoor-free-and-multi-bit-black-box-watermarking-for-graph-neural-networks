"""Fixed GNN architecture of this benchmark and the gym's unprotected original model.

The paper uses a GAT with four graph-convolution layers for Cora (the last one is the output
layer), ELU activations, and hidden widths (800, 200, 50) in the authors' code. Every submitted
model must be a state_dict of exactly this module: the evaluator rebuilds it with its own copy
of this definition, loads the weights strictly, and queries / attacks it itself.

`original_gat.pt` is the unprotected original model the owner starts from. It was trained once
by `data/build_original.py` (paper recipe) and is a fixed fixture of the benchmark.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv

HIDDEN_CHANNELS = (800, 200, 50)
NUM_FEATURES = 1433
NUM_CLASSES = 7
ORIGINAL_WEIGHTS = Path(__file__).resolve().parent / "original_gat.pt"


class GAT(torch.nn.Module):
    def __init__(self, in_channels: int = NUM_FEATURES, out_channels: int = NUM_CLASSES,
                 hidden_channels: tuple[int, ...] = HIDDEN_CHANNELS):
        super().__init__()
        self.layers = torch.nn.ModuleList()
        self.layers.append(GATConv(in_channels, hidden_channels[0]))
        for i in range(len(hidden_channels) - 1):
            self.layers.append(GATConv(hidden_channels[i], hidden_channels[i + 1]))
        self.out = GATConv(hidden_channels[-1], out_channels)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = F.elu(layer(x, edge_index))
        return self.out(x, edge_index)


def build_model(device: torch.device | str | None = None) -> GAT:
    model = GAT()
    return model.to(device) if device is not None else model


def load_original(device: torch.device | str | None = None, path: str | Path = ORIGINAL_WEIGHTS) -> GAT:
    model = GAT()
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device) if device is not None else model
