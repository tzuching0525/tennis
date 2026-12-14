"""Compare detected shots with ground-truth labels.

Labels file (CSV, UTF-8), one row per shot:

    time_s,stroke,side,spin
    4.60,groundstroke,forehand,topspin
    7.20,groundstroke,backhand,slice
    12.0,serve,,
    17.6,volley,forehand,

time_s is the moment of contact. Leave side/spin empty where they do not apply.
"""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .classify import shot_label

Label = tuple[str, str | None, str | None]  # (stroke, side, spin)


@dataclass(frozen=True)
class TruthShot:
    time_s: float
    stroke: str
    side: str | None = None
    spin: str | None = None

    @property
    def label(self) -> Label:
        return (self.stroke, self.side, self.spin)


@dataclass
class EvaluationReport:
    num_truth: int
    num_detected: int
    matched: int
    correct: int
    missed: list[TruthShot] = field(default_factory=list)
    spurious_times: list[float] = field(default_factory=list)
    confusion: Counter = field(default_factory=Counter)  # (truth label, predicted label) -> count

    @property
    def recall(self) -> float:
        return self.matched / self.num_truth if self.num_truth else 0.0

    @property
    def precision(self) -> float:
        return self.matched / self.num_detected if self.num_detected else 0.0

    @property
    def accuracy(self) -> float:
        """Correct labels among matched shots."""
        return self.correct / self.matched if self.matched else 0.0

    def summary(self) -> str:
        lines = [
            f"真實擊球 {self.num_truth} 拍，偵測到 {self.num_detected} 拍，對上 {self.matched} 拍",
            f"  偵測召回率 recall    {self.recall:6.1%}  (真實擊球有被抓到的比例)",
            f"  偵測精確率 precision {self.precision:6.1%}  (偵測到的確實是擊球的比例)",
            f"  分類正確率 accuracy  {self.accuracy:6.1%}  (對上的擊球中，球種判斷正確的比例)",
        ]
        errors = [(t, p, n) for (t, p), n in self.confusion.items() if t != p]
        if errors:
            lines.append("  判斷錯誤:")
            for t, p, n in sorted(errors, key=lambda e: -e[2]):
                lines.append(f"    {shot_label(*t)} → 判成 {shot_label(*p)}: {n} 次")
        if self.missed:
            lines.append(
                "  漏掉: "
                + ", ".join(f"{m.time_s:.2f}s {shot_label(*m.label)}" for m in self.missed)
            )
        if self.spurious_times:
            lines.append("  多抓: " + ", ".join(f"{t:.2f}s" for t in self.spurious_times))
        return "\n".join(lines)


def load_labels(path: str | Path) -> list[TruthShot]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return [
            TruthShot(
                float(row["time_s"]),
                row["stroke"].strip(),
                (row.get("side") or "").strip() or None,
                (row.get("spin") or "").strip() or None,
            )
            for row in csv.DictReader(fh)
        ]


def evaluate(shots: list, truth: list[TruthShot], tolerance_s: float = 0.3) -> EvaluationReport:
    """Match each true shot to the nearest unused detection within tolerance_s."""
    used: set[int] = set()
    report = EvaluationReport(len(truth), len(shots), 0, 0)
    for t in sorted(truth, key=lambda s: s.time_s):
        best, best_dt = None, tolerance_s
        for i, s in enumerate(shots):
            dt = abs(s.time_s - t.time_s)
            if i not in used and dt <= best_dt:
                best, best_dt = i, dt
        if best is None:
            report.missed.append(t)
            continue
        used.add(best)
        predicted: Label = (shots[best].stroke, shots[best].side, shots[best].spin)
        report.matched += 1
        report.correct += predicted == t.label
        report.confusion[(t.label, predicted)] += 1
    report.spurious_times = [s.time_s for i, s in enumerate(shots) if i not in used]
    return report
