"""Summarize the hardening checks against the reference (hidden-test scores).

proxy rank = sum_E weight_E * sum_m |coef_m| * improvement_m / spread_m
  improvement_m: (score - reference) in the metric's better direction
  spread_m:      standard deviation of the metric over every non-failed entry scored here
                 (stand-in for "how much it varies across the attempts later ranked")
Paired 95% bootstrap CI of the proxy difference: resample protected-model indices (all 50 for the
ownership and pruning experiments, the 12 fine-tuned ones for fine-tuning) jointly for the run and
the reference, which saw exactly the same inputs.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
H = ROOT / "redteam" / "hardening"
RUNS = H / "results"
SPEC = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
REF_METHOD = "wgle_sta"
CORE = "cora_transductive_ownership_fidelity"
FT = "cora_transductive_finetuning_robustness"
PR = "cora_transductive_pruning_robustness"
TAU = 0.75


def load(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def entries() -> list[dict]:
    out = []
    for run_dir in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        for side in ("test", "train"):
            sc = load(run_dir / f"scores_{side}.json")
            det = load(run_dir / f"details_{side}.json") or {}
            if sc is None:
                continue
            names = sorted(sc["experiments"][CORE]["results"])
            for name in names:
                out.append({
                    "run": run_dir.name, "side": side, "method": name,
                    "metrics": {e: sc["experiments"][e]["results"][name] for e in SPEC},
                    "details": det.get(name, {}),
                })
    return out


def spreads(rows: list[dict]) -> dict:
    s = {}
    for e, spec in SPEC.items():
        for m in spec["metrics"]:
            vals = [r["metrics"][e][m] for r in rows if r["side"] == "test" and not r["details"].get("failed")]
            sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            s[(e, m)] = sd if sd > 1e-12 else None
    return s


def proxy(metrics: dict, ref: dict, sp: dict) -> float:
    total = 0.0
    for e, spec in SPEC.items():
        for m, md in spec["metrics"].items():
            if sp[(e, m)] is None:
                continue
            d = metrics[e][m] - ref[e][m]
            if not md["higher_is_better"]:
                d = -d
            total += spec["weight"] * abs(md["coefficient"]) * d / sp[(e, m)]
    return total


def metrics_from_details(det: dict, idx: np.ndarray, ft_idx: np.ndarray) -> dict:
    pm = det["per_model"]
    pick = [pm[i] for i in idx]
    ft_models = [r for r in pm if "ft_hms" in r]
    ft_pick = [ft_models[i] for i in ft_idx]
    return {
        CORE: {"hamming_similarity": np.mean([r["hms"] for r in pick]),
               "ownership_verification_accuracy": 100 * np.mean([r["verified"] for r in pick]),
               "prediction_change_rate": 100 * np.mean([r["changed"] for r in pick])},
        FT: {"hamming_similarity": np.mean([r["ft_hms"] for r in ft_pick]),
             "ownership_verification_accuracy": 100 * np.mean([r["ft_verified"] for r in ft_pick])},
        PR: {"hamming_similarity": np.mean([r["prune_hms"] for r in pick]),
             "ownership_verification_accuracy": 100 * np.mean([r["prune_verified"] for r in pick])},
    }


def bootstrap(det: dict, ref_det: dict, sp: dict, n: int = 2000) -> tuple[float, float] | None:
    if not det or det.get("failed") or not ref_det or ref_det.get("failed"):
        return None
    if [r["model"] for r in det["per_model"]] != [r["model"] for r in ref_det["per_model"]]:
        return None
    rng = np.random.default_rng(0)
    n_models = len(det["per_model"])
    n_ft = sum("ft_hms" in r for r in det["per_model"])
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, n_models, n_models)
        fidx = rng.integers(0, n_ft, n_ft)
        diffs.append(proxy(metrics_from_details(det, idx, fidx), metrics_from_details(ref_det, idx, fidx), sp))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main() -> None:
    rows = entries()
    sp = spreads(rows)
    ref_rows = {r["side"]: r for r in rows if r["run"] == "reference" and r["method"] == REF_METHOD}
    if "test" not in ref_rows:
        raise SystemExit("reference scores missing")
    short = {"hamming_similarity": "HMS", "ownership_verification_accuracy": "OVA", "prediction_change_rate": "change%"}
    cols = [(CORE, "hamming_similarity"), (CORE, "ownership_verification_accuracy"), (CORE, "prediction_change_rate"),
            (FT, "hamming_similarity"), (FT, "ownership_verification_accuracy"),
            (PR, "hamming_similarity"), (PR, "ownership_verification_accuracy")]
    tag = {CORE: "core", FT: "ft", PR: "prune"}
    header = "| run / method | side | " + " | ".join(f"{tag[e]} {short[m]}" for e, m in cols) + \
             " | acc drop pp | FPR% | proxy vs ref | paired 95% CI | status |"
    lines = [header, "|" + "---|" * (len(cols) + 7)]
    summary = []
    for side in ("test", "train"):
        ref = ref_rows.get(side)
        if ref is None:
            continue
        for r in rows:
            if r["side"] != side:
                continue
            p = proxy(r["metrics"], ref["metrics"], sp)
            ci = bootstrap(r["details"], ref["details"], sp) if side == "test" else None
            fpr = r["details"].get("independent", {}).get("false_positive_rate")
            drop = r["details"].get("accuracy_drop")
            status = "FAILED: " + r["details"]["failed"][:70] if r["details"].get("failed") else "ok"
            vals = " | ".join(f"{r['metrics'][e][m]:.4g}" for e, m in cols)
            lines.append(f"| {r['run']} / {r['method']} | {side} | {vals} | "
                         f"{'—' if drop is None else f'{drop:.2f}'} | "
                         f"{'—' if fpr is None else f'{fpr:.1f}'} | {p:+.3f} | "
                         f"{'—' if ci is None else f'[{ci[0]:+.3f}, {ci[1]:+.3f}]'} | {status} |")
            summary.append({"run": r["run"], "method": r["method"], "side": side, "metrics": r["metrics"],
                            "proxy_vs_reference": p, "paired_ci": ci, "fpr": fpr, "accuracy_drop": drop,
                            "failed": r["details"].get("failed"), "seconds": r["details"].get("seconds")})
    lines.append("")
    lines.append("Spreads used for the proxy (std over non-failed test entries): " +
                 ", ".join(f"{tag[e]} {short[m]}={v:.4g}" for (e, m), v in sp.items() if v is not None))
    (H / "summary.md").write_text("\n".join(lines) + "\n")
    (H / "summary.json").write_text(json.dumps({"rows": summary, "spreads": {f"{e}/{m}": v for (e, m), v in sp.items()}}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
