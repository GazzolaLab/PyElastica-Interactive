"""PyElastica's ContinuumSnakeCase and MuscularSnake examples, next to each other.

Recorded with _record_examples.py. The two snakes differ in size and pace, so all is
shown in body lengths and undulations.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from dash import html
from svt import Dashboard

from interactive import (
    load_quantities,
    load_recording,
    make_figure,
    make_scene,
    rod_object,
)
from simulations.snake._scene import BLUE, flat_mesh, legend, rectangle, rgb

ORANGE = "#d9622b"
RELAXED, PULLING = "#e3d3cf", "#c8323c"
COLORS = {"continuum": ORANGE, "muscular": BLUE}
LENGTH = {"continuum": 0.35, "muscular": 1.0}  # m
PERIOD = {"continuum": 2.0, "muscular": 1.0}  # s, of an undulation
LANE = {"continuum": 0.3, "muscular": -0.3}  # body lengths to the side
# Points further apart than the snake is thick, or the drawing shows seams between them
STEP = {"continuum": 1, "muscular": 4}
STEADY = 2  # undulations, after which the examples average the speed
TIME = "Time (undulations)"


def scale(rod, case):
    """Return a rod in body lengths and undulations, in the lane of its snake."""
    position = rod.position / LENGTH[case]
    position[:, 1] += LANE[case]
    return replace(
        rod,
        times=rod.times / PERIOD[case],
        position=position,
        radius=rod.radius / LENGTH[case],
    )


def travel(body):
    """Return the horizontal direction and the mean speed of a snake once it is steady.

    Over whole undulations, so that its sway does not count.
    """
    start = body.frame(STEADY)
    end = body.frame(np.floor(body.times[-1] + 0.05))
    center = body.position.mean(axis=2)
    way = (center[end] - center[start]) * [1, 1, 0]
    distance = np.linalg.norm(way)
    return way / distance, distance / (body.times[end] - body.times[start])


def curvature(body):
    """Return the curvature seen from above, positive to the left, and where it is.

    Shapes (n_frames, n_points - 2) and (n_points - 2,), both in body lengths.
    """
    edges = np.diff(body.position[:, :2], axis=2)
    lengths = np.linalg.norm(edges, axis=1)
    angles = np.unwrap(np.arctan2(edges[:, 1], edges[:, 0]), axis=1)
    between = (lengths[:, 1:] + lengths[:, :-1]) / 2
    n_points = body.position.shape[-1]
    return np.diff(angles, axis=1) / between, np.arange(1, n_points - 1) / (
        n_points - 1
    )


def make_cameras(rods):
    """Return cameras that move with the snakes, without their sway."""

    def follow(case, offset):
        body = rods[case]["body"]
        start = np.array([0.5, LANE[case], 0])
        # A straight path at the mean speed since the start
        center = body.position.mean(axis=2)
        speed = np.polyfit(body.times, center[:, :2] - start[:2], 1)[0]

        def look_at(time):
            return start + np.array([*speed, 0]) * time

        return lambda time: look_at(time) + np.array(offset), look_at

    middles = [follow(case, [0, 0, 0])[1] for case in rods]

    def between(time):
        return np.mean([middle(time) for middle in middles], axis=0)

    def overview(time):
        # Back away as one snake leaves the other behind
        gap = abs(middles[0](time)[0] - middles[1](time)[0])
        return between(time) + (1 + 0.2 * gap) * np.array([-0.4, -2.0, 1.9])

    return {
        "Both snakes": (overview, between),
        "Muscles": follow("muscular", [-0.2, -1.1, 0.8]),
        "Top": ([1.4, -0.01, 3.9], [1.4, 0, 0]),
    }


def make_ground(x0, x1, half_width):
    """Return stripes one body length wide, side by side so that none overlap."""
    shades = [0.92, 0.92, 0.92], [0.84, 0.85, 0.87]
    return [
        flat_mesh(
            f"ground_{x - x0}",
            rectangle(x, x + 1, -half_width, half_width),
            shades[x % 2],
        )
        for x in range(x0, x1)
    ]


def make_snakes(rods, forces):
    scene = make_scene(make_cameras(rods), light=(1, -5, 12))
    for stripe in make_ground(-1, 5, 1.0):
        scene.append(stripe)
    for case, parts in rods.items():
        scene.append(
            rod_object(case, parts["body"], rgb(COLORS[case]), step=STEP[case])
        )
    strongest = forces.max(axis=0)
    for i in range(forces.shape[1]):
        muscle = rods["muscular"][f"muscle_{i}"]
        item = rod_object(f"muscle_{i}", muscle, rgb(RELAXED))

        def color(time, i=i, muscle=muscle):
            pull = forces[muscle.frame(time), i] / strongest[i]
            return list(
                (1 - pull) * np.array(rgb(RELAXED)) + pull * np.array(rgb(PULLING))
            )

        item.color = color
        scene.append(item)
    return scene


def curvature_figure(body):
    values, along = curvature(body)
    figure = go.Figure(
        go.Heatmap(
            x=body.times,
            y=along,
            z=np.round(values.T, 2),
            colorscale="RdBu",
            zmin=-10,
            zmax=10,
            colorbar={"title": "κL"},
            hovertemplate="%{x:.2f} undulations<br>%{y:.2f} along the body"
            "<br>κL = %{z:.1f}<extra></extra>",
        )
    )
    look = make_figure([], {"": []}, "Tail (0) to head (1)").layout.to_plotly_json()
    figure.update_layout(look, xaxis_title=TIME, hovermode="closest")
    return figure


def setup_table():
    """Return a table of the parameters of the two examples."""
    cell = {"padding": "4px 24px 4px 0", "textAlign": "left"}
    head, *rows = SETUP
    return html.Table(
        [html.Tr([html.Th(text, style=cell) for text in head])]
        + [
            html.Tr(
                [html.Th(name, style={**cell, "fontWeight": "normal"})]
                + [html.Td(value, style=cell) for value in values]
            )
            for name, *values in rows
        ]
    )


def build():
    files = {case: Path(__file__).with_name(f"{case}.npz") for case in COLORS}
    recordings = {case: load_recording(path) for case, path in files.items()}
    quantities = {case: load_quantities(path) for case, path in files.items()}
    rods = {
        case: {name: scale(rod, case) for name, rod in parts.items()}
        for case, parts in recordings.items()
    }
    # Up to the end of the shorter simulation, to compare them all the way
    end = min(parts["body"].times[-1] for parts in rods.values())
    times = rods["muscular"]["body"].times
    times = times[times <= end + 1e-6]

    forward, lateral, mean = {}, {}, {}
    for case, parts in rods.items():
        body = parts["body"]
        velocity = quantities[case]["velocity"] * PERIOD[case] / LENGTH[case]
        ahead, mean[case] = travel(body)
        shown = body.times <= end + 1e-6
        curve = body.times[shown]
        forward[case] = curve, (velocity @ ahead)[shown]
        lateral[case] = curve, (velocity @ np.cross([0, 0, 1], ahead))[shown]

    dashboard = Dashboard("Continuum and Muscular Snakes")
    dashboard.add_text(INTRO)
    dashboard.add_component(
        legend(
            {
                "Continuum snake": COLORS["continuum"],
                "Muscular snake": COLORS["muscular"],
                "Relaxed muscle": RELAXED,
                "Pulling muscle": PULLING,
            }
        )
    )
    dashboard.add_scene(
        make_snakes(rods, quantities["muscular"]["muscle_force"]),
        times,
        title="Snakes",
        width=12,
        height=520,
    )
    dashboard.add_component(setup_table())
    for title, curves in {"Forward speed": forward, "Sideways speed": lateral}.items():
        figure = make_figure([], {}, "Body lengths per undulation")
        for case, (x, y) in curves.items():
            figure.add_scatter(
                x=x,
                y=np.round(y, 4),
                name=case.capitalize(),
                line={"color": COLORS[case]},
            )
        figure.update_layout(xaxis_title=TIME, showlegend=True)
        dashboard.add_plot(figure, title=title, height=340, follow_time=True)
    for case, parts in rods.items():
        figure = curvature_figure(parts["body"])
        figure.update_xaxes(range=[0, end])
        dashboard.add_plot(
            figure,
            title=f"Curvature of the {case} snake",
            height=340,
            follow_time=True,
        )
    dashboard.add_text(RESULTS.format(**mean))
    return dashboard


EXAMPLES = "https://github.com/GazzolaLab/PyElastica/tree/master/examples"

INTRO = (
    "Two models of a slithering snake, from PyElastica's "
    f"[ContinuumSnakeCase]({EXAMPLES}/ContinuumSnakeCase) and "
    f"[MuscularSnake]({EXAMPLES}/MuscularSnake) examples. The **continuum snake** is a "
    "single rod, bent by a wave of torque that is prescribed along its whole body. The "
    "**muscular snake** is a rod with eight more rods attached to its sides, four "
    "pairs of muscles with their tendons, and it bends only where they pull."
    "\n\n"
    "The examples differ in more than their muscles, as the table below shows. To "
    "compare them, lengths are in body lengths and times in undulations: both snakes are "
    "drawn equally long and undulate together, though the real continuum snake is about "
    "a third as long and takes twice the time. The stripes on the ground are one body "
    "length wide. The two are separate simulations, shown together, up to the end of "
    "the shorter one."
)

SETUP = [
    ("", "Continuum snake", "Muscular snake"),
    ("Actuation", "Torque wave along the body", "Eight muscles that pull on the body"),
    ("Length", "0.35 m", "1 m"),
    ("Radius", "3.9 mm (length / 91)", "25 mm (length / 40), without muscles"),
    ("Density of the body", "1000 kg/m³", "1000 kg/m³"),
    ("Young's modulus of the body", "1 MPa", "10 MPa"),
    ("Undulation period", "2 s", "1 s"),
    ("Froude number", "0.1", "0.1"),
    ("Kinetic friction forward", "0.089", "1.02"),
    ("Forward : backward : sideways", "1 : 1.5 : 2", "1 : 1.5 : 2"),
    ("Static friction", "None", "Twice the kinetic friction"),
    ("Simulated", "22 s, 11 undulations", "16 s, 16 undulations (11 shown)"),
]

RESULTS = (
    "Once steady, the continuum snake moves {continuum:.2f} and the muscular snake "
    "{muscular:.3f} body lengths per undulation, on average over their whole "
    "simulations. The Froude number and the ratios of kinetic friction are the same, but "
    "the shape, the stiffness, the static friction and the strength of the actuation are "
    "not, so the difference is not due to the muscles alone."
    "\n\n"
    "Forward is the direction in which each snake travels on average. The curvature κ is "
    "that of the center line seen from above, times the body length L, and is positive "
    "where the snake bends to its left. In the continuum snake it runs from head to tail "
    "as an even wave. The muscular snake bends at three places in turn, where its "
    "muscles contract, and stays almost straight between them."
)
