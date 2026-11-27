"""Aggregate experiment JSONs into Markdown/CSV tables and PPL convergence plots."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qat_bench.core.device import QAT_BENCH_ROOT


HEADERS = [
    "ID",
    "백본",
    "기법",
    "비트/격자",
    "트랙",
    "시드",
    "LR설정",
    "총토큰",
    "phys_footprint(GiB)",
    "MPS_cur/drv(GiB)",
    "ΔSwap(GiB)",
    "전처리(s)",
    "본학습(s)",
    "총시간(s)",
    "스텝시간(ms, avg±std)",
    "WikiText-2 PPL (step0 -> 중간 -> 최종)",
    "C4 PPL (최종)",
    "비고",
]


def _format_ppl_traj(r: dict[str, Any]) -> str:
    parts = [f"{r.get('wt_ppl_step0', '-')}" ]
    hist = r.get("wt_ppl_history") or {}
    for k, v in hist.items():
        parts.append(f"{k}:{v}")
    parts.append(f"final:{r.get('wt_ppl_final', '-')}")
    return " -> ".join(parts)


def _format_step_time(r: dict[str, Any]) -> str:
    avg_ms = r.get("step_time_ms_avg")
    std_ms = r.get("step_time_ms_std")
    if avg_ms is None:
        return "-"
    if std_ms is None:
        return f"{float(avg_ms):.1f}±N/A"
    return f"{float(avg_ms):.1f}±{float(std_ms):.1f}"


def _to_row(r: dict[str, Any]) -> list[str]:
    return [
        str(r.get("run_id", "")),
        str(r.get("backbone", "")),
        str(r.get("method", "")),
        f"W{r.get('wbits', '')} {r.get('grid', '')}",
        str(r.get("track", "-")),
        str(r.get("seed", "")),
        str(r.get("lr_config", "")),
        f"{r.get('total_tokens', 0):,}",
        f"{r.get('peak_phys_gb', 0.0):.2f}",
        f"{r.get('peak_mps_cur_gb', 0.0):.2f}/{r.get('peak_mps_drv_gb', 0.0):.2f}",
        f"{r.get('delta_swap_gb', 0.0):.3f}",
        f"{r.get('preprocess_time_s', 0.0):.1f}",
        f"{r.get('train_time_s', 0.0):.1f}",
        f"{r.get('total_time_s', 0.0):.1f}",
        _format_step_time(r),
        _format_ppl_traj(r),
        f"{r.get('c4_ppl_final', 0.0):.2f}",
        str(r.get("notes", "")),
    ]


def _plot_curves(records: list[dict[str, Any]], out_dir: Path) -> None:
    fig_tok, ax_tok = plt.subplots(figsize=(8, 5))
    fig_t, ax_t = plt.subplots(figsize=(8, 5))

    has_points = False
    for r in records:
        if r.get("method") == "bf16_baseline" or r.get("diverged"):
            continue
        hist = r.get("wt_ppl_history") or {}
        if not hist:
            continue
        has_points = True
        label = f"{r['run_id']} (W{r['wbits']})"

        xs_tok = [0.0]
        ys_ppl = [float(r["wt_ppl_step0"])]
        xs_min = [float(r.get("preprocess_time_s", 0.0)) / 60.0]

        total_steps = max([int(k) for k in hist.keys() if k.isdigit()] + [1])
        train_min = float(r.get("train_time_s", 0.0)) / 60.0
        for k, v in hist.items():
            if k == "after_s1":
                tok_m = 2.097
                t_m = float(r.get("preprocess_time_s", 0.0)) / 60.0
            elif k.isdigit():
                st = int(k)
                base_m = 2.097 if r["method"] == "efficientqat" else 0.0
                tok_m = base_m + (st * 8192) / 1e6
                t_m = (float(r.get("preprocess_time_s", 0.0)) / 60.0) + train_min * (st / total_steps)
            else:
                continue
            xs_tok.append(tok_m)
            xs_min.append(t_m)
            ys_ppl.append(float(v))

        ax_tok.plot(xs_tok, ys_ppl, marker="o", label=label)
        ax_t.plot(xs_min, ys_ppl, marker="o", label=label)

    if has_points:
        ax_tok.set_xlabel("Cumulative Tokens (M)")
        ax_tok.set_ylabel("WikiText-2 PPL (lower is better)")
        ax_tok.set_title("WikiText-2 PPL vs Cumulative Tokens")
        ax_tok.grid(True, alpha=0.3)
        ax_tok.legend(fontsize=8)
        fig_tok.tight_layout()
        fig_tok.savefig(out_dir / "ppl_vs_tokens.png", dpi=150)

        ax_t.set_xlabel("Elapsed Wall-Clock Time (min)")
        ax_t.set_ylabel("WikiText-2 PPL (lower is better)")
        ax_t.set_title("WikiText-2 PPL vs Elapsed Time (min)")
        ax_t.grid(True, alpha=0.3)
        ax_t.legend(fontsize=8)
        fig_t.tight_layout()
        fig_t.savefig(out_dir / "ppl_vs_time_min.png", dpi=150)

    plt.close(fig_tok)
    plt.close(fig_t)


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize QAT benchmark results into Markdown, CSV, and plots")
    parser.add_argument("--results-dir", type=str, default=str(QAT_BENCH_ROOT / "artifacts" / "results"))
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    json_files = sorted(
        p for p in res_dir.glob("*.json") if not p.name.startswith("microbench_")
    )
    records = [json.loads(p.read_text(encoding="utf-8")) for p in json_files]
    if not records:
        print(f"No experiment result JSONs found in {res_dir}")
        return 0

    rows = [_to_row(r) for r in records]

    # Write CSV
    csv_path = res_dir / "summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(HEADERS)
        writer.writerows(rows)

    # Write Markdown
    md_lines = [
        "| " + " | ".join(HEADERS) + " |",
        "|" + "|".join(["---"] * len(HEADERS)) + "|",
    ]
    for row in rows:
        md_lines.append("| " + " | ".join(row) + " |")
    md_path = res_dir / "summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    _plot_curves(records, res_dir)
    print(f"Wrote {md_path}, {csv_path}, and plots (if step trajectories exist).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
