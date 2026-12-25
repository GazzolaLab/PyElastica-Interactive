"""PyElastica's SolenoidsCase and PlectonemesCase examples, next to each other.

Recorded with _record_twist.py.
"""

from pathlib import Path

import numpy as np
from svt import Dashboard

from interactive import (
    Rod,
    load_quantities,
    load_recording,
    make_figure,
    make_scene,
    rod_object,
)

CASES = ("solenoid", "plectoneme")
LINE_COLOR = [0.85, 0.38, 0.17]


def line_on_surface(rod, normal, between=3):
    """Return a thin line along the side of a rod that its normal points to.

    `normal` is the first director of every element, (n_frames, 3, n_elements).
    `between` points are added from each element to the next, so that the line
    follows the surface where the rod twists strongly.
    """
    n_elements = normal.shape[-1]
    at = np.linspace(0, n_elements - 1, (n_elements - 1) * (between + 1) + 1)
    first = np.minimum(at.astype(int), n_elements - 2)
    weight = at - first

    def interpolate(values):
        return values[..., first] * (1 - weight) + values[..., first + 1] * weight

    def on_elements(values):
        return (values[..., 1:] + values[..., :-1]) / 2

    direction = interpolate(normal)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    radius = interpolate(on_elements(rod.radius))
    position = interpolate(on_elements(rod.position)) + direction * radius[:, None]
    return Rod(rod.times, position, np.full(radius.shape, 0.004))


def following_camera(rod, seconds=1.5):
    """Return the location and the look_at of a camera that keeps a rod in view.

    It looks along -x, and moves smoothly, over about the given time.
    """
    low, high = rod.position.min(axis=2), rod.position.max(axis=2)
    depth, across, up = (high - low + 2 * rod.radius.max()).T
    # What fits in the panel, whichever way the rod points around its axis
    distance = np.maximum(across / 0.7, np.hypot(depth, up) / 0.45) + depth / 2
    view = np.column_stack([(low + high) / 2, distance])
    weights = np.exp(-(((rod.times[:, None] - rod.times) / seconds) ** 2))
    view = weights @ view / weights.sum(axis=1, keepdims=True)

    def look_at(time):
        return view[rod.frame(time), :3]

    def location(time):
        return look_at(time) + view[rod.frame(time), 3] * np.array([1, 0, 0.18])

    return location, look_at


def make_rod_scene(rod, normal):
    scene = make_scene(
        {
            "Follow the rod": following_camera(rod),
            "Side": ([1.9, 0.6, 0.35], [0, 0.6, 0]),
            "Perspective": ([1.4, -0.7, 0.8], [0, 0.5, 0]),
        }
    )
    scene.append(rod_object("rod", rod))
    scene.append(rod_object("line", line_on_surface(rod, normal), LINE_COLOR))
    return scene


def build():
    files = {case: Path(__file__).with_name(f"{case}.npz") for case in CASES}
    rods = {case: load_recording(path)["rod"] for case, path in files.items()}
    quantities = {case: load_quantities(path) for case, path in files.items()}
    # The shorter case rests at its last frame until the longer one ends
    times = max((rod.times for rod in rods.values()), key=lambda times: times[-1])

    dashboard = Dashboard("Solenoid and Plectoneme")
    dashboard.add_text(TEXT)
    for case, rod in rods.items():
        dashboard.add_scene(
            make_rod_scene(rod, quantities[case]["normal"]),
            times,
            title=case.capitalize(),
            height=440,
        )
    curves = {
        case: {name: quantities[case][name] for name in ("link", "writhe", "twist")}
        for case in CASES
    }
    values = np.concatenate([v for case in curves.values() for v in case.values()])
    margin = 0.05 * np.ptp(values)
    for case, rod in rods.items():
        figure = make_figure(
            rod.times,
            {name.capitalize(): value for name, value in curves[case].items()},
            "Turns",
        )
        # The same axes for both, to compare them
        figure.update_xaxes(range=[0, times[-1]])
        figure.update_yaxes(range=[values.min() - margin, values.max() + margin])
        dashboard.add_plot(
            figure,
            title=f"Link, writhe and twist of the {case}",
            height=400,
            follow_time=True,
        )
    dashboard.add_text(TOPOLOGY)
    return dashboard


EXAMPLES = "https://github.com/GazzolaLab/PyElastica/tree/master/examples/RodContactCase/RodSelfContact"

TEXT = (
    "Two soft rods of the same size and material are held at one end and twisted at "
    "the other, until they buckle and coil up. What differs is the pull along them. "
    "The first one is stretched with 300 N before and while it is twisted, and forms "
    "a **solenoid**, a tight coil around the axis. The second one is not pulled, and "
    "its middle folds over and winds around itself, which is a **plectoneme**. These "
    f"are the [SolenoidsCase and PlectonemesCase examples]({EXAMPLES}) of PyElastica."
    "\n\n"
    "The orange line is painted along the side of each rod, to show how it twists. "
    "Play one rod and the other follows. The solenoid is stretched for 10 s, twisted "
    "until 75 s, and then held until 125 s. The plectoneme is twisted from the start "
    "until 50 s and held until its simulation ends at 100 s, where it stays while the "
    "solenoid continues. Each camera follows its rod and zooms with it. Choose Side "
    "in both to compare their sizes."
)

TOPOLOGY = (
    "**Twist** is how much the rod turns about its own centerline, **writhe** is how "
    "much the centerline coils around itself, and **link** is their sum. While a rod "
    "is straight, all of the link is twist. When it buckles, at about 8 s for the "
    "plectoneme and 65 s for the solenoid, part of the twist turns into writhe. "
    "Writhe and link are computed with both ends of the rod extended straight by "
    "10 m, as in the examples."
    "\n\n"
    "The link of the plectoneme drops by 2 near 46.3 s, when a coil slips over the "
    "held end of the rod and so crosses the line extended from it. The examples ask "
    "for 13 turns of the solenoid and 10 of the plectoneme, but their damping also "
    "slows down the end that is turned, so they make 11 and 9."
)
