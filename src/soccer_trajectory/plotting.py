"""Draw a player trajectory on a scaled soccer pitch."""

from collections.abc import Sequence

from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle

from soccer_trajectory.skillcorner import PitchDimensions, PlayerPosition


def draw_pitch(ax: Axes, pitch: PitchDimensions) -> None:
    """Draw the pitch boundary, halfway line, and center circle."""
    half_length = pitch.length_m / 2
    half_width = pitch.width_m / 2
    line_color = "#728779"
    ax.set_facecolor("#f0f6ef")
    ax.add_patch(
        Rectangle(
            (-half_length, -half_width),
            pitch.length_m,
            pitch.width_m,
            fill=False,
            edgecolor=line_color,
        )
    )
    ax.plot([0, 0], [-half_width, half_width], color=line_color, linewidth=1)
    ax.add_patch(Circle((0, 0), 9.15, fill=False, edgecolor=line_color))
    ax.set(
        xlim=(-half_length - 3, half_length + 3),
        ylim=(-half_width - 3, half_width + 3),
    )
    ax.set_aspect("equal")


def plot_player_trajectory(
    positions: Sequence[PlayerPosition],
    pitch: PitchDimensions,
    *,
    title: str,
) -> Figure:
    """Draw the observed path and mark its first and last positions."""
    figure, ax = plt.subplots(figsize=(9, 6.5), layout="constrained")
    draw_pitch(ax, pitch)

    ax.plot(
        [position.x_m for position in positions],
        [position.y_m for position in positions],
        color="#146568",
        linewidth=2.5,
        label="Observed path",
    )
    start, end = positions[0], positions[-1]
    ax.scatter(start.x_m, start.y_m, color="#146568", s=55, zorder=3, label="Start")
    ax.scatter(end.x_m, end.y_m, color="#be562e", s=55, zorder=3, label="End")
    ax.set(title=title, xlabel="Pitch length, x (m)", ylabel="Pitch width, y (m)")
    ax.legend(loc="lower right")
    return figure
