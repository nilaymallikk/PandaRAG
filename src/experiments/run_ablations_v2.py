"""Reduced-sample ablation experiments for PandaRAG v2 (B1–B4).

Runs on the exact same frozen stratified 100-question-per-dataset subset (seed=42)
used by ``results/ablations/A0..A5`` so every variant is directly comparable on
identical question ids.
"""

from __future__ import annotations

import argparse
import json
from statistics import mean
from typing import Any, Sequence

from src import config
from src.analysis import loaders, stats
from src.pipelines.pandarag_v2.pipeline import ABLATIONS, build
from src.pipelines.shared.sampling import stratified_sample

ABLATION_ROOT = config.RESULTS_DIR / "ablations_v2"
SUMMARY_FILE = ABLATION_ROOT / "summary.json"
VARIANTS = ("B1", "B2", "B3", "B4")
SAMPLE_SIZE = 100
SEED = 42


def _load_ok(path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    by_id: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        qid = str(row["question_id"])
        if qid not in by_id or (row.get("success") and not by_id[qid].get("success")):
            by_id[qid] = row
    return {k: v for k, v in by_id.items() if v.get("success")}


def summarise(variants: Sequence[str] = VARIANTS) -> dict[str, Any]:
    a0_root = config.RESULTS_DIR / "ablations" / "A0"
    a0_rows: dict[str, dict[str, Any]] = {}
    for ds in loaders.DATASETS:
        for qid, row in _load_ok(a0_root / f"{ds}.jsonl").items():
            a0_rows[f"{ds}:{qid}"] = row

    rows = []
    for variant in variants:
        v_rows: dict[str, dict[str, Any]] = {}
        for ds in loaders.DATASETS:
            for qid, row in _load_ok(ABLATION_ROOT / variant / f"{ds}.jsonl").items():
                v_rows[f"{ds}:{qid}"] = row
        if not v_rows:
            continue
        vals = list(v_rows.values())
        entry: dict[str, Any] = {
            "variant": variant,
            "flags": ABLATIONS[variant].as_dict(),
            "n": len(vals),
            "em": round(mean(r["exact_match"] for r in vals), 4),
            "f1": round(mean(r["f1"] for r in vals), 4),
            "mean_input_tokens": round(mean(r["input_tokens"] for r in vals), 1),
            "mean_output_tokens": round(mean(r["output_tokens"] for r in vals), 1),
            "mean_context_tokens": round(mean(r.get("context_tokens_estimate", 0) for r in vals), 1),
            "mean_cost_usd": round(mean(r["api_cost_usd"] for r in vals), 6),
            "mean_hops": round(mean((r.get("pandarag_v2") or {}).get("hops_used", 0) for r in vals), 3),
        }
        shared = sorted(set(v_rows) & set(a0_rows))
        if shared:
            left = [v_rows[k] for k in shared]
            right = [a0_rows[k] for k in shared]
            entry["vs_A0"] = stats.compare_pair(
                left, right, metric="f1", label=f"{variant} vs A0", dataset="pooled"
            )
        rows.append(entry)

    payload = {"sample_size_per_dataset": SAMPLE_SIZE, "seed": SEED, "variants": rows}
    ABLATION_ROOT.mkdir(parents=True, exist_ok=True)
    SUMMARY_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run PandaRAG v2 ablations (B1-B4)")
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument("--datasets", nargs="+", default=list(loaders.DATASETS), choices=list(loaders.DATASETS))
    parser.add_argument("--concurrency", type=int, default=3)
    args = parser.parse_args(argv)

    for ds in args.datasets:
        sample = set(stratified_sample(ds, SAMPLE_SIZE, seed=SEED))
        for variant in args.variants:
            build(
                dataset=ds,
                ablation_name=variant,
                sample_ids=sample,
                results_dir=ABLATION_ROOT / variant,
                concurrency=args.concurrency,
                quiet=True,
            )
    summarise(args.variants)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
