"""Command-line entry point for plotting a SkillCorner trajectory."""

from argparse import ArgumentParser, Namespace
from pathlib import Path

from matplotlib import pyplot as plt

from soccer_trajectory.plotting import plot_player_trajectory
from soccer_trajectory.skillcorner import load_pitch_dimensions, load_player_trajectory


def parse_args() -> Namespace:
    """Read the match, player, time window, and output path."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("match_id", type=int)
    parser.add_argument("player_id", type=int)
    parser.add_argument("start_frame", type=int)
    parser.add_argument("--period", type=int, choices=(1, 2), default=1)
    parser.add_argument("--duration", type=int, default=10, metavar="SECONDS")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("outputs/player_path.png"))
    return parser.parse_args()


def main() -> None:
    """Load the requested window and save its plot."""
    args = parse_args()
    match_dir = args.data_dir / str(args.match_id)
    pitch = load_pitch_dimensions(match_dir / f"{args.match_id}_match.json")
    positions = load_player_trajectory(
        match_dir / f"{args.match_id}_tracking_extrapolated.jsonl",
        player_id=args.player_id,
        period=args.period,
        start_frame=args.start_frame,
        duration_seconds=args.duration,
    )
    time_range = f"{positions[0].timestamp} to {positions[-1].timestamp}"
    figure = plot_player_trajectory(
        positions,
        pitch,
        title=f"Player {args.player_id} | {time_range}",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=160)
    plt.close(figure)
    print(f"Saved a plot of {len(positions)} observed positions to {args.output}.")
