"""CLI: bootstrap CIs, paired comparison, CSV/LaTeX tables from per-example JSON."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.paper_report import (
    bootstrap_metrics_from_per_example,
    export_table,
    make_table_row,
    mean_qa_metrics_from_per_example,
    paired_report,
)
from src.utils import load_json, save_json


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Publication metrics: bootstrap and tables from per-example outputs.")
    p.add_argument(
        "--per-example",
        type=str,
        required=True,
        help="Path to epoch_*_per_example.json from training or eval (*_per_example.json).",
    )
    p.add_argument(
        "--compare-per-example",
        type=str,
        default=None,
        help="Optional second per-example JSON (same example order) for paired A vs B bootstrap.",
    )
    p.add_argument("--bootstrap-samples", type=int, default=10_000, help="Bootstrap resamples.")
    p.add_argument("--seed", type=int, default=42, help="RNG seed for bootstrap.")
    p.add_argument("--out-dir", type=str, default="outputs/paper", help="Directory for report JSON and tables.")
    p.add_argument("--label-a", type=str, default="A", help="Row label for primary method.")
    p.add_argument("--label-b", type=str, default="B", help="Row label for comparison method (if two files).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    per_a = load_json(args.per_example)
    if not isinstance(per_a, dict):
        raise ValueError("per-example JSON must be an object.")

    boot = bootstrap_metrics_from_per_example(per_a, n_bootstrap=args.bootstrap_samples, seed=args.seed)
    cal_a = per_a.get("calibration_metrics", {})
    qa_a = mean_qa_metrics_from_per_example(per_a)

    bundle: dict = {
        "primary_path": str(args.per_example),
        "bootstrap": boot,
        "calibration_metrics": cal_a,
        "qa_metrics": qa_a,
    }

    rows = [make_table_row(args.label_a, qa_a, cal_a)]

    if args.compare_per_example:
        per_b = load_json(args.compare_per_example)
        bundle["compare_path"] = str(args.compare_per_example)
        bundle["paired"] = paired_report(per_a, per_b, n_bootstrap=args.bootstrap_samples, seed=args.seed)
        cal_b = per_b.get("calibration_metrics", {})
        qa_b = mean_qa_metrics_from_per_example(per_b)
        bundle["qa_metrics_b"] = qa_b
        rows.append(make_table_row(args.label_b, qa_b, cal_b))

    save_json(out_dir / "paper_report.json", bundle)
    _, _ = export_table(rows, out_dir, base_name="metrics_table")
    print(f"Wrote {out_dir / 'paper_report.json'}")
    print(f"Wrote {out_dir / 'metrics_table.csv'} and {out_dir / 'metrics_table.tex'}")


if __name__ == "__main__":
    main()
