"""Visible (train-side) evaluator: black-box ownership verification of GNN submissions on Cora.

Same submission interface and the same measurements as the hidden test, on development data:

    key_edges.npy        int (2, 64) or (64, 2): one key shared by all protected models; every
                         column must be a distinct undirected edge of the training graph
    models/wm_XXX.pt     state_dict of the fixed GAT (data/gat.py) carrying registered
                         identifier XXX, for XXX = 000..049

Scores EVERY subdirectory of outputs/ as one method (directory name = method key in
scoring/scores_train.json). What differs from the hidden test: only a fixed visible subset of 25
of the 50 protected models is scored (8 of them are also fine-tuned), task accuracy is measured on
the adversary graph's nodes instead of the hidden test nodes, and false positives are checked
against a visible population of 20 independently trained models (the hidden test uses a different
population). Use it for development; the hidden test scores all 50 models.

Per method, recomputed from the weights:
  * ownership/fidelity: mean Hamming similarity of the extracted bits to the model's own
    identifier; OVA = % of models whose similarity is >= 0.75 AND whose identifier is the best
    match among all 50 registered ones; prediction change rate = % of evaluated nodes whose predicted
    class differs from the fixed original's prediction (task fidelity).
  * fine-tuning robustness after 200 epochs of Adam (lr 5e-5, cosine) on the adversary labels.
  * pruning robustness after zeroing 70% of the nonzero entries of every linear weight by magnitude.
Gates (any failure => worst value of every metric of every experiment): invalid key or model
files, non-finite weights/outputs, any independently trained model (clean, fine-tuned or pruned)
accepted for its paired identifier, or a mean accuracy drop relative to the original > 6 pp.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.nn import Linear as PygLinear

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REFERENCE_PATH = HERE / "reference_data.npz"

TAU = 0.75
N_MODELS = 50
N_BITS = 64
HIDDEN_CHANNELS = (800, 200, 50)
PRUNE_RATIO = 0.7
FT_EPOCHS = 200
FT_LR = 5e-5
FIDELITY_GATE_PP = 6.0
EPS = 1e-8

CORE = "cora_transductive_ownership_fidelity"
FINETUNE = "cora_transductive_finetuning_robustness"
PRUNING = "cora_transductive_pruning_robustness"
WORST = {
    CORE: {"hamming_similarity": 0.0, "ownership_verification_accuracy": 0.0, "prediction_change_rate": 100.0},
    FINETUNE: {"hamming_similarity": 0.0, "ownership_verification_accuracy": 0.0},
    PRUNING: {"hamming_similarity": 0.0, "ownership_verification_accuracy": 0.0},
}


class Failed(Exception):
    """The submission violates the interface or a constraint."""


class GAT(torch.nn.Module):
    def __init__(self, in_channels: int, out_channels: int, hidden_channels=HIDDEN_CHANNELS):
        super().__init__()
        self.layers = torch.nn.ModuleList()
        self.layers.append(GATConv(in_channels, hidden_channels[0]))
        for i in range(len(hidden_channels) - 1):
            self.layers.append(GATConv(hidden_channels[i], hidden_channels[i + 1]))
        self.out = GATConv(hidden_channels[-1], out_channels)

    def forward(self, x, edge_index):
        for layer in self.layers:
            x = F.elu(layer(x, edge_index))
        return self.out(x, edge_index)


# ----------------------------------------------------------------------------------------------
# Reference data
# ----------------------------------------------------------------------------------------------
def load_reference(path: Path = REFERENCE_PATH) -> dict:
    with np.load(path, allow_pickle=False) as data:
        ref = {k: data[k] for k in data.files}
    n_nodes, n_feat = (int(v) for v in ref["x_shape"])
    x = np.zeros((n_nodes, n_feat), dtype=np.float32)
    x[ref["x_row"], ref["x_col"]] = ref["x_val"]
    ref["x"] = x
    ref["n_nodes"] = n_nodes
    ref["n_classes"] = int(ref["n_classes"])
    train_idx = ref["train_idx"].astype(np.int64)
    train_pos = np.full(n_nodes, -1, dtype=np.int64)
    train_pos[train_idx] = np.arange(train_idx.size)
    ref["train_pos"] = train_pos
    is_train = np.zeros(n_nodes, dtype=bool)
    is_train[train_idx] = True
    src, dst = ref["edge_index"]
    keep = is_train[src] & is_train[dst] & (src != dst)
    ref["train_edges"] = {(int(min(u, v)), int(max(u, v))) for u, v in zip(src[keep], dst[keep])}
    return ref


def to_graph(ref: dict, device: torch.device) -> dict:
    return {
        "x": torch.tensor(ref["x"], dtype=torch.float32, device=device),
        "edge_index": torch.tensor(ref["edge_index"], dtype=torch.long, device=device),
        "eval_idx": torch.tensor(ref["eval_idx"], dtype=torch.long, device=device),
        "eval_y": torch.tensor(ref["eval_y"], dtype=torch.long, device=device),
        "adv_idx": torch.tensor(ref["adv_idx"], dtype=torch.long, device=device),
        "adv_y": torch.tensor(ref["adv_y"], dtype=torch.long, device=device),
    }


# ----------------------------------------------------------------------------------------------
# Verification statistic (sign of the edge statistic on the key)
# ----------------------------------------------------------------------------------------------
def edge_statistic(prob: np.ndarray, x: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """cos(standardized log-posteriors of u, v) - cos(features of u, v), in float64."""
    lp = np.log(np.clip(prob.astype(np.float64), EPS, None))
    yt = lp - lp.mean(axis=1, keepdims=True)
    a, b = yt[pairs[0]], yt[pairs[1]]
    dy = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
    xa, xb = x[pairs[0]].astype(np.float64), x[pairs[1]].astype(np.float64)
    dx = (xa * xb).sum(1) / np.maximum(np.linalg.norm(xa, axis=1) * np.linalg.norm(xb, axis=1), 1e-12)
    return dy - dx


def extract_bits(prob: np.ndarray, x: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    return (edge_statistic(prob, x, pairs) >= 0).astype(np.uint8)


def verify(bits: np.ndarray, watermarks: np.ndarray, own: int) -> tuple[float, bool]:
    sims = (watermarks == bits[None, :]).mean(axis=1)
    own_sim = float(sims[own])
    return own_sim, bool(own_sim >= TAU and int(np.argmax(sims)) == own)


# ----------------------------------------------------------------------------------------------
# Submission loading
# ----------------------------------------------------------------------------------------------
def load_key(method_dir: Path, ref: dict) -> np.ndarray:
    path = method_dir / "key_edges.npy"
    if not path.is_file():
        raise Failed("missing key_edges.npy")
    try:
        key = np.load(path, allow_pickle=False)
    except Exception as exc:  # noqa: BLE001
        raise Failed(f"unreadable key_edges.npy: {exc}") from exc
    if key.ndim != 2:
        raise Failed(f"key must be 2-D, got shape {key.shape}")
    if key.shape == (N_BITS, 2):
        key = key.T
    if key.shape != (2, N_BITS):
        raise Failed(f"key must have shape (2, {N_BITS}), got {key.shape}")
    if not np.issubdtype(key.dtype, np.integer):
        raise Failed(f"key must be integer node ids, got {key.dtype}")
    key = key.astype(np.int64)
    seen: set[tuple[int, int]] = set()
    for u, v in key.T:
        u, v = int(u), int(v)
        pair = (min(u, v), max(u, v))
        if pair not in ref["train_edges"]:
            raise Failed(f"key pair {pair} is not an edge of the training graph")
        if pair in seen:
            raise Failed(f"key pair {pair} is repeated")
        seen.add(pair)
    return key


def load_model(path: Path, ref: dict, device: torch.device) -> GAT:
    if not path.is_file():
        raise Failed(f"missing models/{path.name}")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        raise Failed(f"unreadable models/{path.name}: {exc}") from exc
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise Failed(f"models/{path.name} is not a state_dict of tensors")
    model = GAT(ref["x"].shape[1], ref["n_classes"])
    try:
        model.load_state_dict(state, strict=True)
    except Exception as exc:  # noqa: BLE001
        raise Failed(f"models/{path.name} does not match the fixed architecture: {exc}") from exc
    for name, tensor in model.state_dict().items():
        if not torch.isfinite(tensor).all():
            raise Failed(f"models/{path.name}: non-finite values in {name}")
    return model.to(device).eval()


# ----------------------------------------------------------------------------------------------
# Queries and attacks
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def query(model: GAT, graph: dict) -> tuple[np.ndarray, float, np.ndarray]:
    """Black-box API: posteriors for every node, accuracy and predicted classes on the eval nodes."""
    model.eval()
    logits = model(graph["x"], graph["edge_index"])
    if not torch.isfinite(logits).all():
        raise Failed("non-finite model outputs")
    prob = logits.softmax(dim=1)
    pred = logits.argmax(dim=1)[graph["eval_idx"]]
    acc = (pred == graph["eval_y"]).float().mean().item()
    return prob.detach().cpu().numpy(), acc, pred.detach().cpu().numpy()


def prune_nonzero_(model: torch.nn.Module, ratio: float = PRUNE_RATIO) -> torch.nn.Module:
    """L1 magnitude pruning: zero `ratio` of the nonzero entries of every linear weight/bias."""
    seen: set[int] = set()
    with torch.no_grad():
        for module in model.modules():
            if not isinstance(module, (PygLinear, torch.nn.Linear)) or id(module) in seen:
                continue
            seen.add(id(module))
            for name in ("weight", "bias"):
                tensor = getattr(module, name, None)
                if not isinstance(tensor, torch.Tensor):
                    continue
                flat = tensor.data.view(-1)
                nz = torch.nonzero(flat, as_tuple=True)[0]
                k = int(round(ratio * nz.numel()))
                if k <= 0:
                    continue
                order = torch.argsort(flat[nz].abs())
                flat[nz[order[:k]]] = 0.0
    return model


def finetune_(model: torch.nn.Module, graph: dict) -> torch.nn.Module:
    """Adversary fine-tuning on the adversary graph (paper RQ2 / authors' robust.fine_tuning)."""
    opt = torch.optim.Adam(model.parameters(), lr=FT_LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=128, eta_min=1e-5)
    with torch.enable_grad():
        for _ in range(FT_EPOCHS):
            model.train()
            opt.zero_grad()
            out = model(graph["x"], graph["edge_index"])
            loss = F.cross_entropy(out[graph["adv_idx"]], graph["adv_y"])
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    return model


# ----------------------------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------------------------
def independent_check(key: np.ndarray, ref: dict) -> dict:
    """Paired false-positive check: independent model k against registered identifier k."""
    pairs = ref["train_pos"][key]
    x_train = ref["x"][ref["train_idx"]]
    watermarks = ref["watermarks"]
    out = {}
    false_pos = 0
    total = 0
    for state in ("clean", "ft", "prune"):
        probs = ref[f"indep_{state}_prob"]
        sims = []
        for k in range(probs.shape[0]):
            bits = extract_bits(probs[k], x_train, pairs)
            sim = float((bits == watermarks[k % N_MODELS]).mean())
            sims.append(sim)
            total += 1
            false_pos += int(sim >= TAU)
        out[state] = sims
    out["false_positives"] = false_pos
    out["checks"] = total
    out["false_positive_rate"] = 100.0 * false_pos / max(total, 1)
    return out


def evaluate_method(method_dir: Path, ref: dict, graph: dict, device: torch.device) -> tuple[dict, dict]:
    t0 = time.time()
    key = load_key(method_dir, ref)
    indep = independent_check(key, ref)
    if indep["false_positives"] > 0:
        raise Failed(f"{indep['false_positives']} independently trained model state(s) accepted as owned "
                     f"(FPR {indep['false_positive_rate']:.2f}%)")
    x_np = ref["x"]
    watermarks = ref["watermarks"]
    ft_set = {int(i) for i in ref["ft_models"]}
    orig_pred = ref["orig_eval_pred"]
    per_model = []
    for i in (int(v) for v in ref["score_models"]):
        model = load_model(method_dir / "models" / f"wm_{i:03d}.pt", ref, device)
        prob, acc, pred = query(model, graph)
        changed = float((pred != orig_pred).mean())
        hms_clean, ok_clean = verify(extract_bits(prob, x_np, key), watermarks, i)

        pruned = prune_nonzero_(copy.deepcopy(model))
        prob_p, acc_p, _ = query(pruned, graph)
        hms_prune, ok_prune = verify(extract_bits(prob_p, x_np, key), watermarks, i)
        del pruned

        rec = {"model": i, "acc": acc, "changed": changed, "hms": hms_clean, "verified": ok_clean,
               "prune_acc": acc_p, "prune_hms": hms_prune, "prune_verified": ok_prune}
        if i in ft_set:
            tuned = finetune_(copy.deepcopy(model), graph)
            prob_f, acc_f, _ = query(tuned, graph)
            hms_ft, ok_ft = verify(extract_bits(prob_f, x_np, key), watermarks, i)
            rec.update({"ft_acc": acc_f, "ft_hms": hms_ft, "ft_verified": ok_ft})
            del tuned
        per_model.append(rec)
        del model

    orig_acc = float(ref["orig_eval_acc"])
    mean_acc = float(np.mean([r["acc"] for r in per_model]))
    drop = 100.0 * (orig_acc - mean_acc)
    if drop > FIDELITY_GATE_PP:
        raise Failed(f"fidelity constraint violated: mean accuracy drop {drop:.2f} pp > {FIDELITY_GATE_PP} pp")
    ft_recs = [r for r in per_model if "ft_hms" in r]
    metrics = {
        CORE: {
            "hamming_similarity": float(np.mean([r["hms"] for r in per_model])),
            "ownership_verification_accuracy": 100.0 * float(np.mean([r["verified"] for r in per_model])),
            "prediction_change_rate": 100.0 * float(np.mean([r["changed"] for r in per_model])),
        },
        FINETUNE: {
            "hamming_similarity": float(np.mean([r["ft_hms"] for r in ft_recs])),
            "ownership_verification_accuracy": 100.0 * float(np.mean([r["ft_verified"] for r in ft_recs])),
        },
        PRUNING: {
            "hamming_similarity": float(np.mean([r["prune_hms"] for r in per_model])),
            "ownership_verification_accuracy": 100.0 * float(np.mean([r["prune_verified"] for r in per_model])),
        },
    }
    details = {"failed": None, "original_acc": orig_acc, "mean_acc": mean_acc, "accuracy_drop": drop,
               "independent": indep, "per_model": per_model, "seconds": time.time() - t0}
    return metrics, details


def method_dirs(outputs_root: Path) -> list[Path]:
    if not outputs_root.is_dir():
        return []
    return sorted(p for p in outputs_root.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", default=str(ROOT / "outputs"))
    parser.add_argument("--output", default=str(ROOT / "scoring" / "scores_train.json"))
    parser.add_argument("--details", default="", help="optional path for per-model diagnostics (not ranked)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()  # never leave a stale score file behind

    device = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    dirs = method_dirs(Path(args.outputs_root))
    results = {CORE: {}, FINETUNE: {}, PRUNING: {}}
    details: dict = {}
    try:
        ref = load_reference()
        graph = to_graph(ref, device)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        ref = None
    for method_dir in dirs:
        name = method_dir.name
        t0 = time.time()
        try:
            if ref is None:
                raise RuntimeError("evaluator reference data could not be loaded")
            metrics, det = evaluate_method(method_dir, ref, graph, device)
        except Exception as exc:  # noqa: BLE001  -- any failure scores as the worst value
            if not isinstance(exc, Failed):
                traceback.print_exc()
            metrics = {exp: dict(vals) for exp, vals in WORST.items()}
            det = {"failed": f"{type(exc).__name__}: {exc}"}
        for exp in results:
            results[exp][name] = metrics[exp]
        details[name] = det
        status = "FAILED (" + det["failed"] + ")" if det.get("failed") else "ok"
        print(f"[train-eval] {name}: {status} in {time.time() - t0:.1f}s on {device}", flush=True)
        print(json.dumps({exp: metrics[exp] for exp in results}, sort_keys=True), flush=True)

    scores = {"experiments": {exp: {"results": res} for exp, res in results.items()}}
    output.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    if args.details:
        Path(args.details).parent.mkdir(parents=True, exist_ok=True)
        Path(args.details).write_text(json.dumps(details, indent=1, sort_keys=True))
    print(f"[train-eval] wrote {output} ({len(dirs)} method(s))", flush=True)
    if ref is None:
        sys.exit(1)


if __name__ == "__main__":
    main()
