"""Edge vision latency profiler on synthetic frames (stdlib only).

Implements a small classical pipeline (grayscale -> box blur -> Sobel
edges -> threshold count) over generated frames and measures latency
percentiles. It profiles this CPU code path only; it makes no claim
about any camera, accelerator, or neural model.
"""
from __future__ import annotations

import math
import random
import statistics
import time
from dataclasses import dataclass

Frame = list[list[tuple[int, int, int]]]  # rows of (r, g, b)


def synthetic_frame(width: int, height: int, seed: int = 0) -> Frame:
    rng = random.Random(seed)
    frame: Frame = []
    for y in range(height):
        row = []
        for x in range(width):
            # Smooth gradient + a bright rectangle + deterministic noise.
            base = int(255 * (x + y) / max(width + height, 1))
            if width // 4 <= x < width // 2 and height // 4 <= y < height // 2:
                base = 230
            noise = rng.randint(-8, 8)
            v = max(0, min(255, base + noise))
            row.append((v, max(0, min(255, 255 - v)), v // 2))
        frame.append(row)
    return frame


def to_grayscale(frame: Frame) -> list[list[int]]:
    return [[int(0.299 * r + 0.587 * g + 0.114 * b) for r, g, b in row] for row in frame]


def box_blur(gray: list[list[int]]) -> list[list[int]]:
    h, w = len(gray), len(gray[0]) if gray else 0
    out = [[0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            total = count = 0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w:
                        total += gray[ny][nx]
                        count += 1
            out[y][x] = total // count
    return out


def sobel_edge_count(gray: list[list[int]], threshold: int = 80) -> int:
    h, w = len(gray), len(gray[0]) if gray else 0
    count = 0
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            gx = (gray[y-1][x+1] + 2*gray[y][x+1] + gray[y+1][x+1]
                  - gray[y-1][x-1] - 2*gray[y][x-1] - gray[y+1][x-1])
            gy = (gray[y+1][x-1] + 2*gray[y+1][x] + gray[y+1][x+1]
                  - gray[y-1][x-1] - 2*gray[y-1][x] - gray[y-1][x+1])
            if math.hypot(gx, gy) >= threshold:
                count += 1
    return count


def process_frame(frame: Frame) -> dict:
    gray = to_grayscale(frame)
    blurred = box_blur(gray)
    return {"width": len(frame[0]) if frame else 0, "height": len(frame),
            "edge_pixels": sobel_edge_count(blurred)}


@dataclass
class ProfileReport:
    width: int
    height: int
    frames: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    max_ms: float
    fps_at_mean: float
    edge_pixels_last: int


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, math.ceil(pct / 100 * len(sorted_values)) - 1)
    return sorted_values[max(idx, 0)]


def profile(width: int = 96, height: int = 72, frames: int = 30, seed: int = 7) -> ProfileReport:
    if width < 3 or height < 3 or frames < 1:
        raise ValueError("require width,height >= 3 and frames >= 1")
    latencies, last = [], {}
    for i in range(frames):
        frame = synthetic_frame(width, height, seed + i)
        start = time.perf_counter()
        last = process_frame(frame)  # frame generation excluded from timing
        latencies.append((time.perf_counter() - start) * 1000)
    ordered = sorted(latencies)
    mean = statistics.fmean(latencies)
    return ProfileReport(width, height, frames, round(mean, 4),
                         round(_percentile(ordered, 50), 4), round(_percentile(ordered, 95), 4),
                         round(max(latencies), 4), round(1000 / mean, 2) if mean else 0.0,
                         last.get("edge_pixels", 0))
