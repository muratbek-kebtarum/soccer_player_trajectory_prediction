"""Read a player's observed positions and the pitch size from SkillCorner files."""

import json
from dataclasses import dataclass
from pathlib import Path

FRAMES_PER_SECOND = 10


@dataclass(frozen=True)
class PlayerPosition:
    """One on-screen observation in pitch coordinates."""

    frame: int
    timestamp: str
    x_m: float
    y_m: float


@dataclass(frozen=True)
class PitchDimensions:
    """Pitch dimensions in meters."""

    length_m: float
    width_m: float


def load_pitch_dimensions(metadata_path: Path) -> PitchDimensions:
    """Read the actual pitch size from the match metadata."""
    with metadata_path.open(encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)

    return PitchDimensions(
        length_m=metadata["pitch_length"],
        width_m=metadata["pitch_width"],
    )


def load_player_trajectory(
    tracking_path: Path,
    *,
    player_id: int,
    period: int,
    start_frame: int,
    duration_seconds: int,
) -> list[PlayerPosition]:
    """Read a complete window of on-screen positions, including both ends."""
    if start_frame < 0 or duration_seconds <= 0:
        raise ValueError("Use a nonnegative start frame and a positive duration.")

    end_frame = start_frame + duration_seconds * FRAMES_PER_SECOND
    positions = []
    with tracking_path.open(encoding="utf-8") as tracking_file:
        for line in tracking_file:
            frame = json.loads(line)
            frame_number = frame["frame"]
            if frame_number > end_frame:
                break
            if frame_number < start_frame or frame["period"] != period:
                continue

            for player in frame["player_data"]:
                if player["player_id"] != player_id:
                    continue
                if (
                    player["is_detected"]
                    and player["x"] is not None
                    and player["y"] is not None
                    and frame["timestamp"] is not None
                ):
                    positions.append(
                        PlayerPosition(
                            frame=frame_number,
                            timestamp=frame["timestamp"],
                            x_m=player["x"],
                            y_m=player["y"],
                        )
                    )
                break

    expected_frames = list(range(start_frame, end_frame + 1))
    if [position.frame for position in positions] != expected_frames:
        raise ValueError(
            f"Player {player_id} needs one on-screen position in every frame "
            f"from {start_frame} to {end_frame} in period {period}. "
            "Choose a different window."
        )
    return positions
