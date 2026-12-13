"""Aggregate call traces into the latency table + chart for the README.

    python scripts/latency_report.py                     # reads runs/calls/*.json
    python scripts/latency_report.py --chart docs/latency_breakdown.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vaanidesk.observability.latency import STAGES, percentile  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/calls")
    ap.add_argument("--chart", default="")
    args = ap.parse_args()

    files = sorted(Path(args.runs).glob("*.json"))
    if not files:
        raise SystemExit(f"no call traces in {args.runs} - make some calls first")

    v2v: list[float] = []
    stages: dict[str, list[float]] = {name: [] for name, _, _ in STAGES}
    calls = interruptions = backchannels = 0
    cost_per_min: list[float] = []
    for f in files:
        trace = json.loads(f.read_text(encoding="utf-8"))
        calls += 1
        interruptions += trace.get("interruptions", 0)
        backchannels += trace.get("backchannels_ignored", 0)
        if trace.get("cost", {}).get("inr_per_min") is not None and trace.get("duration_s", 0) > 10:
            cost_per_min.append(trace["cost"]["inr_per_min"])
        for turn in trace["latency"]["per_turn"]:
            if turn.get("voice_to_voice_ms") is not None:
                v2v.append(turn["voice_to_voice_ms"])
            for k, v in (turn.get("stages_ms") or {}).items():
                if v is not None and k in stages:
                    stages[k].append(v)

    print(f"\nCalls: {calls}   Turns measured: {len(v2v)}   Interruptions: {interruptions}   "
          f"Backchannels ignored: {backchannels}")
    print("\n| Metric | p50 (ms) | p95 (ms) | n |\n|---|---|---|---|")
    print(f"| **Voice-to-voice** | {percentile(v2v, 50)} | {percentile(v2v, 95)} | {len(v2v)} |")
    for name, vals in stages.items():
        print(f"| {name} | {percentile(vals, 50)} | {percentile(vals, 95)} | {len(vals)} |")
    if cost_per_min:
        print(f"\nCost: median Rs {percentile(cost_per_min, 50)}/min")

    if args.chart:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        names = list(stages)
        p50 = [percentile(stages[n], 50) or 0 for n in names]
        fig, ax = plt.subplots(figsize=(8, 2.4))
        left = 0.0
        for n, v in zip(names, p50, strict=True):
            ax.barh(["p50 turn"], [v], left=left, label=f"{n} ({v:.0f} ms)")
            left += v
        ax.set_xlabel("milliseconds")
        ax.set_title(f"Voice-to-voice latency breakdown (p50 total {percentile(v2v, 50)} ms)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.45), ncol=3, fontsize=8, frameon=False)
        fig.tight_layout()
        Path(args.chart).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.chart, dpi=160)
        print(f"chart -> {args.chart}")


if __name__ == "__main__":
    main()
