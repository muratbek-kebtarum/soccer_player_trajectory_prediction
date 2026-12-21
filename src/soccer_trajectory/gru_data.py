"""Build and partition detected single-player windows from SkillCorner."""

import hashlib
import json
import math
import random
from collections import deque
from pathlib import Path

import numpy as np

from .skillcorner import FRAMES_PER_SECOND

HISTORY = 2 * FRAMES_PER_SECOND
FUTURE = 2 * FRAMES_PER_SECOND
SPLIT_SIZES = {"train": 10, "validation": 2, "calibration": 4, "test": 4}


def build_windows(tracking_path: Path, metadata_path: Path, report=None):
    """Keep 40 consecutive detected frames, sampled every second."""
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    home_id = metadata["home_team"]["id"]
    is_home = {player["id"]: player["team_id"] == home_id
               for player in metadata["players"]}
    home_side = metadata["home_team_side"]
    if len(home_side) != 2 or set(home_side) != {"left_to_right", "right_to_left"}:
        raise ValueError(f"{metadata_path}: invalid home_team_side")

    counts = {name: [0, 0, 0] for name in ("all", "slow", "medium", "fast")}
    total = detected = empty = 0
    frames = deque(maxlen=HISTORY + FUTURE)
    positions, keys, origins, signs = [], [], [], []
    previous_frame, previous_period = None, None
    with tracking_path.open(encoding="utf-8") as file:
        for line in file:
            if line.startswith("version https://git-lfs.github.com/spec"):
                raise ValueError(f"{tracking_path}: Git LFS pointer. Fetch the tracking file.")
            row = json.loads(line)
            frame, period = row["frame"], row["period"]
            if previous_frame is not None and frame <= previous_frame:
                raise ValueError(f"{tracking_path}: frames must increase strictly")
            if previous_frame is None or period != previous_period or frame != previous_frame + 1:
                frames.clear()
            previous_frame, previous_period = frame, period
            if period not in (1, 2):
                continue
            frames.append({
                player["player_id"]: (player["x"], player["y"])
                for player in row["player_data"]
                if player["is_detected"] is True
                and player["x"] is not None and player["y"] is not None
                and math.isfinite(player["x"]) and math.isfinite(player["y"])
            })
            total += len(row["player_data"])
            detected += len(frames[-1])
            empty += int(not row["player_data"])
            start = frame - HISTORY - FUTURE + 1
            if len(frames) != frames.maxlen or start % FRAMES_PER_SECOND:
                continue
            history = list(frames)[:HISTORY]
            eligible = set(history[0]).intersection(*history)
            seen = eligible.intersection(*list(frames)[HISTORY:])
            for player in eligible:
                speed = math.dist(history[-1][player], history[-3][player]) * FRAMES_PER_SECOND / 2
                group = "slow" if speed < 2 else "fast" if speed > 4 else "medium"
                for name in ("all", group):
                    counts[name][0] += 1
                    counts[name][1] += int(player in frames[-1])
                    counts[name][2] += int(player in seen)
            for player_id in sorted(seen):
                player_positions = [points[player_id] for points in frames]
                home_right = home_side[period - 1] == "left_to_right"
                signs.append(1 if home_right == is_home[player_id] else -1)
                positions.append(player_positions)
                keys.append((period, start + HISTORY - 1, player_id))
                origins.append(player_positions[HISTORY - 1])

    if not positions:
        raise ValueError(f"{tracking_path}: no complete detected player windows")
    if report is not None:
        report.update(empty_frames=empty, player_rows=total, detected_rows=detected,
                      detected_fraction=detected / total, groups={
            name: dict(histories=n, endpoint=end, retained=keep,
                       retention=keep / n if n else None)
            for name, (n, end, keep) in counts.items()
        })
    points = np.asarray(positions, dtype=np.float32)
    origin = np.asarray(origins, dtype=np.float32)
    sign = np.asarray(signs, dtype=np.int8)
    relative = (points - origin[:, None, :]) * sign[:, None, None]
    return {
        "history": relative[:, :HISTORY],
        "future": relative[:, HISTORY:],
        "keys": np.asarray(keys, dtype=np.int64),
        "origin": origin,
        "sign": sign,
    }


def prepare_matches(raw: Path, cache: Path, match_ids: list[str]):
    if not match_ids:
        match_ids = sorted(
            path.name for path in raw.iterdir()
            if path.is_dir() and path.name.isdecimal()
        )
    if not match_ids:
        raise ValueError(f"{raw}: no match folders found")
    cache.mkdir(parents=True, exist_ok=True)
    for match_id in match_ids:
        source = raw / match_id / match_id
        report = {"match": match_id}
        arrays = build_windows(
            source.with_name(f"{match_id}_tracking_extrapolated.jsonl"),
            source.with_name(f"{match_id}_match.json"), report,
        )
        temporary = cache / f"{match_id}.tmp.npz"
        np.savez(temporary, **arrays)
        report["sha256"] = digest(temporary)
        temporary.replace(cache / f"{match_id}.npz")
        save_json(cache / f"{match_id}.quality.json", report)
        print(f"{match_id}: {len(arrays['history']):,} windows", flush=True)


def lock_split(cache: Path, output: Path, seed: int):
    match_ids = sorted(path.stem for path in cache.glob("*.npz") if path.stem.isdecimal())
    if len(match_ids) != sum(SPLIT_SIZES.values()):
        raise ValueError("The study split needs exactly 20 prepared matches.")
    inspected = {"1886347", "1925299", "2017461"}
    remaining = [match_id for match_id in match_ids if match_id not in inspected]
    random.Random(seed).shuffle(remaining)
    ordered = sorted(inspected.intersection(match_ids)) + remaining
    split = {}
    offset = 0
    for name, count in SPLIT_SIZES.items():
        split[name] = ordered[offset:offset + count]
        offset += count
    quality = quality_report(cache, split)
    write_json(output, split)
    save_json(output.with_suffix(".quality.json"), quality)


def read_split(path: Path):
    split = json.loads(path.read_text(encoding="utf-8"))
    if set(split) != set(SPLIT_SIZES) or any(
        not isinstance(split[name], list) or len(split[name]) != count
        for name, count in SPLIT_SIZES.items()
    ):
        raise ValueError(f"Expected split sizes {SPLIT_SIZES}")
    ids = [match_id for group in split.values() for match_id in group]
    if any(not isinstance(value, str) or not value.isdecimal() for value in ids):
        raise ValueError("Match IDs must be strings of digits.")
    if len(set(ids)) != len(ids):
        raise ValueError("Each match must occur only once in the split.")
    return split


def load_windows(cache: Path, match_id: str):
    with np.load(cache / f"{match_id}.npz") as arrays:
        return arrays["history"], arrays["future"]


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(data, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as file:
        file.write(serialized + "\n")

def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def quality_report(cache, split):
    report = {}
    for group, ids in split.items():
        rows = []
        for match in ids:
            row = json.loads((cache / f"{match}.quality.json").read_text())
            if row["match"] != match or row["sha256"] != digest(cache / f"{match}.npz"):
                raise ValueError(f"Stale quality report for {match}. Rebuild the cache.")
            rows.append(row)
        report[group] = rows
    return report


def save_json(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
