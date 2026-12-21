"""Validate the exact data allowed in the public dashboard."""

import json
import math
from pathlib import Path

PILOT = ("validation_nll", "validation_error_2s_m", "seconds", "peak_cuda_mib")
METHODS = (
    "velocity_circle", "linear_circle", "gru_circle",
    "gru_adaptive_circle", "gru_ellipse",
)
FULL = ("method", "joint_coverage", "mean_area_m2", "mean_error_m")


def load_public_metrics(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"pilot", "full_runs"}:
        raise ValueError("Unexpected public metrics fields")
    validate_numbers(data["pilot"], PILOT)
    if any(data["pilot"][key] < 0 for key in PILOT[1:]):
        raise ValueError("Pilot error, time, and memory must be nonnegative")
    rows = data["full_runs"]
    if not isinstance(rows, list) or len(rows) > len(METHODS):
        raise ValueError("Expected one aggregate per method")
    seen = set()
    for row in rows:
        validate_numbers(row, FULL, skip="method")
        method = row["method"]
        if method not in METHODS or method in seen:
            raise ValueError("Unknown or duplicate method")
        seen.add(method)
        if not 0 <= row["joint_coverage"] <= 1:
            raise ValueError("Coverage must be a fraction")
        if min(row["mean_error_m"], row["mean_area_m2"]) < 0:
            raise ValueError("Error and area must be nonnegative")
    return data


def validate_numbers(row, fields, skip=None):
    if not isinstance(row, dict) or set(row) != set(fields):
        raise ValueError("Unexpected metric fields")
    if any(type(row[key]) not in (int, float) or not math.isfinite(row[key])
           for key in fields if key != skip):
        raise ValueError("Expected finite numeric metrics")


if __name__ == "__main__":
    load_public_metrics(Path(__file__).with_name("results.json"))
