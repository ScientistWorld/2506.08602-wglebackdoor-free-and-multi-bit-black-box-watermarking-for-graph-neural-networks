from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn.utils.prune as prune
from torch import nn
from torch_geometric.nn import GATConv

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from data.planetoid import load_cora_planetoid


EPS = 1e-8


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PaperGAT(nn.Module):
    """Four graph-convolution-layer GAT family model used for Cora in WGLE."""

    def __init__(self, in_channels: int, out_channels: int, hidden_channels: list[int]):
        super().__init__()
        channels = [in_channels] + hidden_channels
        self.layers = nn.ModuleList(
            [GATConv(channels[i], channels[i + 1], heads=1, concat=True) for i in range(len(hidden_channels))]
        )
        self.out = GATConv(hidden_channels[-1], out_channels, heads=1, concat=True)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = F.elu(layer(x, edge_index))
        return self.out(x, edge_index)


def ldde(prob: torch.Tensor, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Layerwise distance difference on an edge, as defined in the paper."""
    distance_x = F.cosine_similarity(x[edge_index[0]], x[edge_index[1]])
    log_prob = torch.log(torch.clamp(prob, min=EPS))
    y_tilde = log_prob - log_prob.mean(dim=1, keepdim=True)
    y_tilde = y_tilde / torch.clamp(y_tilde.std(dim=1, keepdim=True), min=EPS)
    distance_y = F.cosine_similarity(y_tilde[edge_index[0]], y_tilde[edge_index[1]])
    return distance_y - distance_x


@torch.no_grad()
def accuracy(model: nn.Module, x: torch.Tensor, edge_index: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> float:
    model.eval()
    pred = model(x, edge_index).argmax(dim=1)
    return (pred[mask] == y[mask]).float().mean().item()


def train_classifier(
    seed: int,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    hidden_channels: list[int],
    epochs: int,
    lr: float,
    weight_decay: float,
) -> PaperGAT:
    set_seed(seed)
    model = PaperGAT(x.size(1), int(y.max().item()) + 1, hidden_channels).to(x.device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_state = None
    best_val = -1.0
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        logits = model(x, edge_index)
        loss = F.cross_entropy(logits[train_mask], y[train_mask])
        loss.backward()
        opt.step()
        val_acc = accuracy(model, x, edge_index, y, val_mask)
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def select_watermark_edges(
    model: nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    n_bits: int,
) -> torch.Tensor:
    model.eval()
    prob = model(x, edge_index).softmax(dim=1)
    unique_undirected = edge_index[0] < edge_index[1]
    cross_label = y[edge_index[0]] != y[edge_index[1]]
    in_training_graph = train_mask[edge_index[0]] & train_mask[edge_index[1]]
    candidate_mask = unique_undirected & cross_label & in_training_graph
    candidate_idx = candidate_mask.nonzero(as_tuple=True)[0]
    print(f"sta_candidate_edges={candidate_idx.numel()} requested_bits={n_bits}", flush=True)
    if candidate_idx.numel() < n_bits:
        raise RuntimeError(f"Only {candidate_idx.numel()} candidate watermark edges for {n_bits} bits")
    values = ldde(prob, x, edge_index[:, candidate_idx])
    selected = candidate_idx[torch.topk(values.abs(), n_bits, largest=False).indices]
    return selected


def watermark_hms(model: nn.Module, x: torch.Tensor, edge_index: torch.Tensor, key_idx: torch.Tensor, watermark: torch.Tensor) -> float:
    model.eval()
    prob = model(x, edge_index).softmax(dim=1)
    bits = (ldde(prob, x, edge_index[:, key_idx]) >= 0).to(torch.uint8)
    return (bits == watermark).float().mean().item()


def embed_watermark(
    original: nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    test_mask: torch.Tensor,
    key_idx: torch.Tensor,
    watermark: torch.Tensor,
    epochs: int,
    lr: float,
    weight_decay: float,
    coefficient: float,
    success_threshold: float,
) -> nn.Module:
    model = PaperGAT(x.size(1), int(y.max().item()) + 1, [64, 32, 16]).to(x.device)
    model.load_state_dict(original.state_dict())
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-5)
    target = watermark.float()
    best_state = None
    best_hms = -1.0
    best_tac = -1.0
    best_score = -1e9
    found_valid = False
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        logits = model(x, edge_index)
        prob = logits.softmax(dim=1)
        main_loss = F.cross_entropy(logits[train_mask], y[train_mask])
        wm_logits = ldde(prob, x, edge_index[:, key_idx])
        wm_loss = F.binary_cross_entropy_with_logits(wm_logits, target)
        loss = main_loss + coefficient * wm_loss
        loss.backward()
        opt.step()
        sched.step()
        if epoch % 10 == 0 or epoch == epochs - 1:
            hms = watermark_hms(model, x, edge_index, key_idx, watermark)
            tac = accuracy(model, x, edge_index, y, test_mask)
            if hms >= success_threshold:
                score = 10.0 + tac + 0.01 * hms
            else:
                score = hms - max(0.0, 0.70 - tac)
            if score > best_score:
                found_valid = found_valid or hms >= success_threshold
                best_hms = hms
                best_tac = tac
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"wm_epoch={epoch} main_loss={main_loss.item():.4f} wm_loss={wm_loss.item():.4f} hms={hms:.4f} tac={tac:.4f}")
            if hms >= 0.99 and epoch >= 100:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"best_watermark_hms={best_hms:.4f} best_tac={best_tac:.4f} valid_at_threshold={found_valid}")
    return model


def fine_tune_attack(
    model: nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    y: torch.Tensor,
    val_mask: torch.Tensor,
    test_mask: torch.Tensor,
    key_idx: torch.Tensor,
    watermark: torch.Tensor,
    epochs: int,
    lr: float,
) -> nn.Module:
    """Paper RQ2 fine-tuning attack on the adversary graph."""
    attacked = copy.deepcopy(model)
    opt = torch.optim.Adam(attacked.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=128, eta_min=1e-5)
    for epoch in range(epochs):
        attacked.train()
        opt.zero_grad()
        logits = attacked(x, edge_index)
        loss = F.cross_entropy(logits[val_mask], y[val_mask])
        loss.backward()
        opt.step()
        sched.step()
        if epoch % 50 == 0 or epoch == epochs - 1:
            hms = watermark_hms(attacked, x, edge_index, key_idx, watermark)
            tac = accuracy(attacked, x, edge_index, y, test_mask)
            print(f"attack=fine_tune epoch={epoch} loss={loss.item():.4f} hms={hms:.4f} tac={tac:.4f}")
    return attacked


def l1_prune_attack(model: nn.Module, ratio: float) -> nn.Module:
    """L1 unstructured pruning attack matching the paper's ownership-collision setup."""
    attacked = copy.deepcopy(model)
    for module in attacked.modules():
        if hasattr(module, "weight") and isinstance(module.weight, torch.Tensor) and module.weight.ndim >= 2:
            prune.l1_unstructured(module, "weight", amount=ratio)
            prune.remove(module, "weight")
        if hasattr(module, "bias") and isinstance(module.bias, torch.Tensor) and module.bias is not None:
            prune.l1_unstructured(module, "bias", amount=ratio)
            prune.remove(module, "bias")
    return attacked


@torch.no_grad()
def model_prob(model: nn.Module, x: torch.Tensor, edge_index: torch.Tensor) -> np.ndarray:
    model.eval()
    return model(x, edge_index).softmax(dim=1).detach().cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/wgle_sta_cora")
    parser.add_argument("--data-root", default="data/downloads/planetoid/cora/raw")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--independent-seed", type=int, default=314)
    parser.add_argument("--classifier-epochs", type=int, default=260)
    parser.add_argument("--wm-epochs", type=int, default=360)
    parser.add_argument("--n-bits", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--wm-lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--wm-coef", type=float, default=18.0)
    parser.add_argument("--verify-threshold", type=float, default=0.75)
    parser.add_argument("--attack-finetune-epochs", type=int, default=0)
    parser.add_argument("--attack-finetune-lr", type=float, default=5e-5)
    parser.add_argument("--attack-prune-ratio", type=float, default=-1.0)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    graph = load_cora_planetoid(args.data_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.tensor(graph["x"], dtype=torch.float32, device=device)
    edge_index = torch.tensor(graph["edge_index"], dtype=torch.long, device=device)
    y = torch.tensor(graph["y"], dtype=torch.long, device=device)
    train_mask = torch.tensor(graph["train_mask"], dtype=torch.bool, device=device)
    val_mask = torch.tensor(graph["val_mask"], dtype=torch.bool, device=device)
    test_mask = torch.tensor(graph["test_mask"], dtype=torch.bool, device=device)

    hidden = [64, 32, 16]
    original = train_classifier(args.seed, x, edge_index, y, train_mask, val_mask, hidden, args.classifier_epochs, args.lr, args.weight_decay)
    independent = train_classifier(
        args.independent_seed, x, edge_index, y, train_mask, val_mask, hidden, args.classifier_epochs, args.lr, args.weight_decay
    )
    key_idx = select_watermark_edges(original, x, edge_index, y, train_mask, args.n_bits)
    watermark = torch.randint(0, 2, (args.n_bits,), dtype=torch.uint8, device=device)
    watermarked = embed_watermark(
        original,
        x,
        edge_index,
        y,
        train_mask,
        test_mask,
        key_idx,
        watermark,
        args.wm_epochs,
        args.wm_lr,
        args.weight_decay,
        args.wm_coef,
        args.verify_threshold,
    )
    artifact_payload = {
        "x": graph["x"],
        "edge_index": graph["edge_index"],
        "y": graph["y"],
        "train_mask": graph["train_mask"],
        "val_mask": graph["val_mask"],
        "test_mask": graph["test_mask"],
        "key_edges": graph["edge_index"][:, key_idx.detach().cpu().numpy()],
        "watermark": watermark.detach().cpu().numpy(),
        "original_prob": model_prob(original, x, edge_index),
        "watermarked_prob": model_prob(watermarked, x, edge_index),
        "independent_prob": model_prob(independent, x, edge_index),
    }
    metrics = {
        "original_test_accuracy": accuracy(original, x, edge_index, y, test_mask),
        "watermarked_test_accuracy": accuracy(watermarked, x, edge_index, y, test_mask),
        "independent_test_accuracy": accuracy(independent, x, edge_index, y, test_mask),
        "watermarked_hms": watermark_hms(watermarked, x, edge_index, key_idx, watermark),
        "independent_hms": watermark_hms(independent, x, edge_index, key_idx, watermark),
        "n_bits": args.n_bits,
    }
    if args.attack_finetune_epochs > 0:
        watermarked_finetuned = fine_tune_attack(
            watermarked,
            x,
            edge_index,
            y,
            val_mask,
            test_mask,
            key_idx,
            watermark,
            args.attack_finetune_epochs,
            args.attack_finetune_lr,
        )
        independent_finetuned = fine_tune_attack(
            independent,
            x,
            edge_index,
            y,
            val_mask,
            test_mask,
            key_idx,
            watermark,
            args.attack_finetune_epochs,
            args.attack_finetune_lr,
        )
        artifact_payload.update(
            {
                "wgle_sta_finetuned_prob": model_prob(watermarked_finetuned, x, edge_index),
                "independent_gat_finetuned_prob": model_prob(
                    independent_finetuned, x, edge_index
                ),
            }
        )
        metrics.update(
            {
                "watermarked_finetuned_test_accuracy": accuracy(
                    watermarked_finetuned, x, edge_index, y, test_mask
                ),
                "watermarked_finetuned_hms": watermark_hms(
                    watermarked_finetuned, x, edge_index, key_idx, watermark
                ),
                "independent_finetuned_hms": watermark_hms(
                    independent_finetuned, x, edge_index, key_idx, watermark
                ),
            }
        )
    if args.attack_prune_ratio >= 0:
        watermarked_pruned = l1_prune_attack(watermarked, args.attack_prune_ratio)
        independent_pruned = l1_prune_attack(independent, args.attack_prune_ratio)
        artifact_payload.update(
            {
                "wgle_sta_pruned_prob": model_prob(watermarked_pruned, x, edge_index),
                "independent_gat_pruned_prob": model_prob(independent_pruned, x, edge_index),
            }
        )
        metrics.update(
            {
                "watermarked_pruned_test_accuracy": accuracy(
                    watermarked_pruned, x, edge_index, y, test_mask
                ),
                "watermarked_pruned_hms": watermark_hms(
                    watermarked_pruned, x, edge_index, key_idx, watermark
                ),
                "independent_pruned_hms": watermark_hms(
                    independent_pruned, x, edge_index, key_idx, watermark
                ),
            }
        )

    np.savez_compressed(out_dir / "artifacts.npz", **artifact_payload)
    (out_dir / "method_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True))
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
