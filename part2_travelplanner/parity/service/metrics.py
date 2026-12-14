"""Minimal Prometheus text-format metrics (no extra dependency)."""

from __future__ import annotations

import threading
from collections import defaultdict

LATENCY_BUCKETS = (5, 15, 30, 60, 120, 240, 480)


class Metrics:
    def __init__(self):
        self._lock = threading.Lock()
        self.counters: dict[tuple, float] = defaultdict(float)
        self.hist: dict[str, list[int]] = defaultdict(lambda: [0] * (len(LATENCY_BUCKETS) + 1))
        self.hist_sum: dict[str, float] = defaultdict(float)

    def inc(self, name: str, value: float = 1.0, **labels) -> None:
        with self._lock:
            self.counters[(name, tuple(sorted(labels.items())))] += value

    def observe(self, name: str, seconds: float) -> None:
        with self._lock:
            i = next((k for k, b in enumerate(LATENCY_BUCKETS) if seconds <= b), len(LATENCY_BUCKETS))
            self.hist[name][i] += 1
            self.hist_sum[name] += seconds

    def render(self, gauges: dict[str, float]) -> str:
        lines = []
        with self._lock:
            for (name, labels), v in sorted(self.counters.items()):
                lab = ",".join(f'{k}="{val}"' for k, val in labels)
                lines.append(f"{name}{{{lab}}} {v}" if lab else f"{name} {v}")
            for name, counts in self.hist.items():
                cum = 0
                for b, c in zip([*LATENCY_BUCKETS, "+Inf"], counts, strict=True):
                    cum += c
                    lines.append(f'{name}_bucket{{le="{b}"}} {cum}')
                lines.append(f"{name}_count {cum}")
                lines.append(f"{name}_sum {self.hist_sum[name]:.3f}")
        for name, v in gauges.items():
            lines.append(f"{name} {v}")
        return "\n".join(lines) + "\n"
