"""What the dashboards of the Snake Learning paper share."""

import numpy as np
import plotly.graph_objects as go
from dash import html
from svt import Mesh, Sphere, SphereSweep

from interactive import make_figure

PAPER = (
    "[Zhang et al., *Soft Snakes in Complex Three-Dimensional Environments*, "
    "Advanced Science (2026)](https://doi.org/10.1002/advs.79286)"
)
LENGTH = 0.8  # of the snake
STEP = 1.0  # seconds between two actions of a policy

BLUE = "#4a5fc1"
RED = "#c8323c"
# Friction of the ground, as in the paper
ANISOTROPIC_GROUND = [0.86, 0.87, 0.89]
ISOTROPIC_GROUND = [0.94, 0.92, 0.72]

# Thresholds on H1 in N, with the names of the paper. It gives the values of Hs
# and Hr. Hi is read from its Figure 5c.
H_SWITCH = 0.375
H_RAISE = 0.4375
H_ISOTROPIC = 0.2


def rgb(color):
    """Turn "#rrggbb" into three numbers from 0 to 1."""
    return [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]


def flat_mesh(name, corners, color, faces=None):
    """Return a flat, single-colored piece of ground.

    Without `faces`, triangles of corner indices, `corners` is a convex polygon.
    """
    corners = np.asarray(corners, dtype=float)
    if faces is None:
        faces = [[0, i, i + 1] for i in range(1, len(corners) - 1)]
    mesh = Mesh(name, vertices=corners.T, faces_indices=np.array(faces).T)
    mesh.color = color
    mesh.finish.ambient = 0.35
    mesh.finish.phong = 0
    return mesh


def rectangle(x0, x1, y0, y1, z=0.0):
    return [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]


def disk(radius, n=96):
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [(radius * np.cos(a), radius * np.sin(a), 0) for a in angles]


def square_around_disk(half_size, radius, n=96):
    """Return the corners and faces of a square that `disk` fills the hole of.

    `n` must be a multiple of 8, for the square to have its corners.
    """
    inner = np.array(disk(radius, n))
    outer = inner * half_size / np.abs(inner).max(axis=1, keepdims=True)
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces += [[i, n + i, n + j], [i, n + j, j]]
    return np.concatenate([inner, outer]), faces


def grid_lines(half_size, z=0.006, width=0.008):
    """Return lines one snake length apart.

    They are high enough above the ground for browsers to tell the two apart from
    far away, and lower than the snakes.
    """
    lines = []
    ticks = np.arange(-round(half_size / LENGTH), round(half_size / LENGTH) + 1)
    for i, tick in enumerate(ticks * LENGTH):
        for axis, corners in {
            "x": rectangle(tick - width, tick + width, -half_size, half_size, z),
            "y": rectangle(-half_size, half_size, tick - width, tick + width, z),
        }.items():
            lines.append(flat_mesh(f"grid_{axis}_{i}", corners, [0.72, 0.72, 0.72]))
    return lines


def path_object(name, rod, color, radius=0.003, step=5):
    """Return the whole path of a snake's center, as a thin line."""
    center = rod.position.mean(axis=2)[::step].T
    color = 0.55 * np.asarray(color) + 0.45  # paler than the snake
    line = SphereSweep(name, center, np.full(center.shape[1], radius))
    line.color = list(color)
    line.finish.ambient = 0.5
    line.finish.phong = 0
    return line


def target_object(position, radius=0.05):
    target = Sphere("target", position=np.asarray(position, float), radius=radius)
    target.color = [0.05, 0.05, 0.05]
    target.finish.ambient = 0.4
    return target


def legend(entries):
    """Return a line that names the colors of snakes. `entries` maps name to color."""
    items = []
    for name, color in entries.items():
        swatch = {
            "display": "inline-block",
            "width": 24,
            "height": 6,
            "borderRadius": 3,
            "marginRight": 8,
            "verticalAlign": "middle",
            "background": color,
        }
        items.append(
            html.Span([html.Span(style=swatch), name], style={"marginRight": 24})
        )
    return html.Div(items)


def duration(values, times):
    """Return the time at which a signal, which is NaN from then on, ends."""
    return times[np.flatnonzero(np.isfinite(values))[-1]]


def sensing_figure(times, quantities, snake, sensor, color):
    """Return a figure of what one group of oscillators senses.

    `sensor` is 0 for the lateral and 1 for the vertical force.
    """
    number = sensor + 1
    figure = go.Figure()
    figure.add_scatter(
        x=times,
        y=quantities[f"{snake}_force"][:, sensor],
        name="Noisy force",
        mode="markers",
        marker={"color": "#a5adba", "size": 3},
    )
    figure.add_scatter(
        x=times,
        y=quantities[f"{snake}_estimate"][:, sensor],
        name=f"Oscillator output ĥ<sub>{number}</sub>",
        line={"color": "#30343b", "width": 1},
    )
    steps, values = per_step(times, quantities[f"{snake}_H"][:, sensor])
    figure.add_scatter(
        x=steps,
        y=values,
        name=f"H<sub>{number}</sub>, input of the policy",
        mode="markers+lines",
        line={"color": color, "width": 2},
        marker={"size": 5},
    )
    return style(figure, "Force (N)")


def per_step(times, values):
    """Return the times and values at which H is updated, once per undulation."""
    steps = np.arange(1, int(times[-1] / STEP + 1e-6) + 1) * STEP
    frames = np.abs(times[:, None] - steps).argmin(axis=0)
    finite = np.isfinite(values[frames])
    return steps[finite], values[frames][finite]


def threshold_figure(times, curves, thresholds, raised=None):
    """Return a figure of H1, with lines at the thresholds.

    `curves` maps a name to its (H1, color), `thresholds` a name to its
    (value, color). `raised` is 1 while the snake raises its head, which is shaded.
    """
    figure = go.Figure()
    if raised is not None:
        edges = np.diff(np.concatenate([[0], np.nan_to_num(raised) > 0.5, [0]]))
        starts, ends = np.flatnonzero(edges > 0), np.flatnonzero(edges < 0)
        for start, end in zip(starts, ends):
            figure.add_vrect(
                x0=times[start],
                x1=times[min(end, len(times) - 1)],
                fillcolor="#f2b84b",
                opacity=0.3,
                line_width=0,
                layer="below",
            )
    for name, (values, color) in curves.items():
        steps, points = per_step(times, values)
        figure.add_scatter(
            x=steps,
            y=points,
            name=name,
            mode="markers+lines",
            line={"color": color, "width": 1.5},
            marker={"size": 5},
        )
    for name, (value, color) in thresholds.items():
        figure.add_hline(
            y=value,
            line={"color": color, "dash": "dash", "width": 1.5},
            annotation={"text": name, "font": {"color": color}, "xanchor": "left"},
            annotation_position="right",
        )
    style(figure, "H<sub>1</sub> (N)")
    return figure.update_layout(
        margin={"r": 40}, yaxis_rangemode="tozero", showlegend=len(curves) > 1
    )


def style(figure, y_title):
    """Give a figure the look of `make_figure`."""
    look = make_figure([], {"": []}, y_title).layout.to_plotly_json()
    return figure.update_layout(look).update_layout(showlegend=True)
