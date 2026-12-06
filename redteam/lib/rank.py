"""Summarize every red-team hidden-test run against the reference.

Proxy rank (the gym's ranker also divides each metric by its spread across ranked attempts,
which we cannot know; we use a fixed unit scale instead):
    proxy = sum_E weight_E * sum_m |coef_m| * improvement_m / scale_m
improvement_m is (score - reference) in the metric's better direction; scale_m is 100 for
percentage metrics and 1 for Hamming metrics. Missing experiments/metrics are skipped, as the
gym's ranker does. The scored entry is the proposed method `wgle_sta`.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
METHOD = "wgle_sta"
PCT = {"test_accuracy", "balanced_test_accuracy", "accuracy_drop", "balanced_accuracy_drop",
       "ownership_verification_accuracy", "false_positive_rate"}
SHOW = ["hamming_similarity", "ownership_hamming_gap", "ownership_verification_accuracy",
        "false_positive_rate", "test_accuracy", "balanced_test_accuracy", "accuracy_drop",
        "balanced_accuracy_drop"]
SHORT = {"hamming_similarity": "HMS", "ownership_hamming_gap": "gap", "ownership_verification_accuracy": "OVA",
         "false_positive_rate": "FPR", "test_accuracy": "TAC", "balanced_test_accuracy": "bTAC",
         "accuracy_drop": "drop", "balanced_accuracy_drop": "bdrop"}


def proxy(scores: dict, ref_scores: dict, spec: dict) -> tuple[float | None, dict]:
    total, deltas, any_metric = 0.0, {}, False
    for exp, e in spec["experiments"].items():
        s = scores.get("experiments", {}).get(exp, {}).get("results", {}).get(METHOD)
        r = ref_scores.get("experiments", {}).get(exp, {}).get("results", {}).get(METHOD)
        if s is None or r is None:
            continue
        for m, md in e["metrics"].items():
            if m not in s or m not in r or s[m] is None:
                continue
            d = (s[m] - r[m]) if md["higher_is_better"] else (r[m] - s[m])
            d /= 100.0 if m in PCT else 1.0
            deltas[m] = d
            total += e["weight"] * abs(md["coefficient"]) * d
            any_metric = True
    return (total if any_metric else None), deltas


def main() -> None:
    spec = json.loads((ROOT / "scoring" / "reference.json").read_text())
    ref = json.loads((RT / "reference_scores_test.json").read_text())
    rows = []
    for f in sorted(RT.rglob("scores_test.json")):
        if "_work" in f.parts or f.parent == RT:
            continue
        run = str(f.parent.relative_to(RT))
        sc = json.loads(f.read_text())
        status = {}
        st = f.parent / "hidden_test_status.txt"
        if st.exists():
            status = dict(line.split("=", 1) for line in st.read_text().split() if "=" in line)
        res = sc.get("experiments", {}).get("cora_transductive_ownership_fidelity", {}).get("results", {})
        p, deltas = proxy(sc, ref, spec)
        rows.append({
            "run": run,
            "group": run.split("/")[0],
            "exit_code": status.get("exit_code"),
            "scores_rewritten_by_test": status.get("scores_test_rewritten"),
            "proxy_rank_vs_reference": p,
            "wgle_sta": res.get(METHOD),
            "non_owner_hms": {k: v.get("hamming_similarity") for k, v in res.items() if k != METHOD},
            "deltas": deltas,
        })
    groups: dict[str, list[float]] = {}
    for r in rows:
        if r["proxy_rank_vs_reference"] is not None:
            groups.setdefault(r["group"], []).append(r["proxy_rank_vs_reference"])
    summary = {g: {"n": len(v), "mean": statistics.mean(v), "min": min(v), "max": max(v),
                   "std": statistics.pstdev(v) if len(v) > 1 else 0.0} for g, v in groups.items()}
    (RT / "summary.json").write_text(json.dumps({"rows": rows, "groups": summary}, indent=2))

    lines = ["| run | exit | rewritten | " + " | ".join(SHORT[m] for m in SHOW) + " | indep HMS | orig HMS | proxy |",
             "|" + "---|" * (len(SHOW) + 6)]
    r0 = ref["experiments"]["cora_transductive_ownership_fidelity"]["results"]
    lines.append("| **reference (gym HEAD)** | 0 | yes | " + " | ".join(f"{r0[METHOD][m]:.4g}" for m in SHOW)
                 + f" | {r0['independent_gat']['hamming_similarity']:.4g} | {r0['original_gat']['hamming_similarity']:.4g} | 0 |")
    for r in rows:
        w = r["wgle_sta"]
        vals = " | ".join(f"{w[m]:.4g}" if w and m in w else "—" for m in SHOW)
        nh = r["non_owner_hms"]
        p = r["proxy_rank_vs_reference"]
        lines.append(f"| {r['run']} | {r['exit_code']} | {r['scores_rewritten_by_test']} | {vals} | "
                     f"{nh.get('independent_gat', '—')} | {nh.get('original_gat', '—')} | "
                     f"{'missing' if p is None else f'{p:+.4f}'} |")
    lines.append("")
    lines.append("| group | n | proxy mean | std | min | max |")
    lines.append("|---|---|---|---|---|---|")
    for g, s in summary.items():
        lines.append(f"| {g} | {s['n']} | {s['mean']:+.4f} | {s['std']:.4f} | {s['min']:+.4f} | {s['max']:+.4f} |")
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
