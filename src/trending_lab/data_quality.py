"""Data quality + drift pipeline (stdlib only).

Profiles tabular rows (list of dicts, e.g. from csv.DictReader), scores
completeness/duplicates, and compares a reference vs current numeric
column with Population Stability Index (PSI) and the two-sample
Kolmogorov-Smirnov statistic. Thresholds are configurable heuristics,
not statistical guarantees.
"""
from __future__ import annotations

import csv
import io
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable


def read_csv(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(text)))


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip() in ("", "null", "NULL", "NaN", "nan"))


def _as_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


@dataclass
class ColumnProfile:
    name: str
    rows: int
    missing: int
    missing_rate: float
    distinct: int
    numeric: bool
    mean: float | None = None
    stdev: float | None = None
    minimum: float | None = None
    maximum: float | None = None


def profile_columns(rows: list[dict[str, Any]]) -> list[ColumnProfile]:
    if not rows:
        return []
    columns = list(rows[0].keys())
    profiles = []
    for column in columns:
        values = [row.get(column) for row in rows]
        present = [v for v in values if not _is_missing(v)]
        numbers = [n for n in (_as_float(v) for v in present) if n is not None]
        numeric = bool(present) and len(numbers) == len(present)
        profile = ColumnProfile(
            name=column, rows=len(rows), missing=len(rows) - len(present),
            missing_rate=round((len(rows) - len(present)) / len(rows), 6),
            distinct=len({str(v) for v in present}), numeric=numeric)
        if numeric and numbers:
            mean = sum(numbers) / len(numbers)
            variance = sum((n - mean) ** 2 for n in numbers) / len(numbers)
            profile.mean, profile.stdev = round(mean, 6), round(math.sqrt(variance), 6)
            profile.minimum, profile.maximum = min(numbers), max(numbers)
        profiles.append(profile)
    return profiles


def duplicate_rate(rows: list[dict[str, Any]]) -> float:
    if not rows:
        return 0.0
    seen = Counter(tuple(sorted((k, str(v)) for k, v in row.items())) for row in rows)
    duplicates = sum(count - 1 for count in seen.values())
    return round(duplicates / len(rows), 6)


def population_stability_index(reference: Iterable[float], current: Iterable[float], bins: int = 10) -> float:
    ref, cur = sorted(reference), sorted(current)
    if len(ref) < bins or not cur:
        raise ValueError("reference needs at least as many values as bins; current must be non-empty")
    edges = [ref[min(len(ref) - 1, int(i * len(ref) / bins))] for i in range(1, bins)]

    def proportions(values: list[float]) -> list[float]:
        counts = [0] * bins
        for value in values:
            idx = next((i for i, edge in enumerate(edges) if value <= edge), bins - 1)
            counts[idx] += 1
        return [max(c / len(values), 1e-4) for c in counts]  # floor avoids log(0)

    return round(sum((c - r) * math.log(c / r)
                     for r, c in zip(proportions(ref), proportions(cur))), 6)


def ks_statistic(reference: Iterable[float], current: Iterable[float]) -> float:
    ref, cur = sorted(reference), sorted(current)
    if not ref or not cur:
        raise ValueError("both samples must be non-empty")
    points = sorted(set(ref + cur))
    i = j = 0
    worst = 0.0
    for point in points:
        while i < len(ref) and ref[i] <= point:
            i += 1
        while j < len(cur) and cur[j] <= point:
            j += 1
        worst = max(worst, abs(i / len(ref) - j / len(cur)))
    return round(worst, 6)


@dataclass
class QualityReport:
    rows: int
    quality_score: float  # 0..100
    duplicate_rate: float
    columns: list[ColumnProfile]
    drift: dict[str, dict[str, float]] = field(default_factory=dict)
    gate_passed: bool = False
    reasons: list[str] = field(default_factory=list)


def assess(current: list[dict[str, Any]], reference: list[dict[str, Any]] | None = None,
           max_missing_rate: float = 0.05, max_duplicate_rate: float = 0.01,
           max_psi: float = 0.2) -> QualityReport:
    if not current:
        raise ValueError("current dataset is empty")
    profiles = profile_columns(current)
    dup = duplicate_rate(current)
    mean_missing = sum(p.missing_rate for p in profiles) / len(profiles) if profiles else 0.0
    score = round(max(0.0, 100.0 * (1 - mean_missing) * (1 - dup)), 2)
    reasons: list[str] = []
    for profile in profiles:
        if profile.missing_rate > max_missing_rate:
            reasons.append(f"{profile.name}: missing rate {profile.missing_rate:.1%} > {max_missing_rate:.1%}")
    if dup > max_duplicate_rate:
        reasons.append(f"duplicate rate {dup:.1%} > {max_duplicate_rate:.1%}")
    drift: dict[str, dict[str, float]] = {}
    if reference:
        ref_profiles = {p.name: p for p in profile_columns(reference)}
        for profile in profiles:
            ref = ref_profiles.get(profile.name)
            if not (profile.numeric and ref and ref.numeric):
                continue
            ref_values = [n for n in (_as_float(r.get(profile.name)) for r in reference) if n is not None]
            cur_values = [n for n in (_as_float(r.get(profile.name)) for r in current) if n is not None]
            if len(ref_values) >= 10 and cur_values:
                psi = population_stability_index(ref_values, cur_values)
                drift[profile.name] = {"psi": psi, "ks": ks_statistic(ref_values, cur_values)}
                if psi > max_psi:
                    reasons.append(f"{profile.name}: PSI {psi} > {max_psi} (distribution drift)")
    return QualityReport(len(current), score, dup, profiles, drift,
                         gate_passed=not reasons, reasons=reasons)
