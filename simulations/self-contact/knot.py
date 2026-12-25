"""PyElastica's KnotCase example: a controller ties a rod into an overhand knot.

Recorded with _record_knot.py.
"""

from pathlib import Path

from svt import Dashboard

from interactive import (
    arrow_objects,
    load_quantities,
    load_recording,
    make_figure,
    make_scene,
    rod_object,
)

TARGET_COLORS = ([0.85, 0.1, 0.1], [0.1, 0.6, 0.15], [0.1, 0.25, 0.9])
ORIENTATION_COLOR = [0.55, 0.55, 0.55]


def add_target(scene, rod, position, orientation):
    """Draw the pose that the controller leads the moving end to."""
    for axis, color in enumerate(TARGET_COLORS):
        arrow = arrow_objects(
            f"target_{axis}",
            lambda time: position[rod.frame(time)],
            lambda time, axis=axis: 0.3 * orientation[rod.frame(time), axis],
            color,
            radius=0.007,
        )
        for part in arrow:
            scene.append(part)


def add_orientation(scene, rod, orientation):
    """Draw the second director of every element, as the example does."""
    centers = (rod.position[:, :, 1:] + rod.position[:, :, :-1]) / 2
    for element in range(centers.shape[-1]):
        arrow = arrow_objects(
            f"orientation_{element}",
            lambda time, i=element: centers[rod.frame(time), :, i],
            lambda time, i=element: 0.15 * orientation[rod.frame(time), 1, :, i],
            ORIENTATION_COLOR,
            radius=0.0025,
        )
        for part in arrow:
            scene.append(part)


def build():
    recording = Path(__file__).with_suffix(".npz")
    rod = load_recording(recording)["rod"]
    quantities = load_quantities(recording)

    scene = make_scene(
        {
            "Perspective": ([1.6, -1.5, 0.5], [0.6, 0, 0]),
            "Front": ([0.6, -1.8, 0], [0.6, 0, 0]),
            "Close to the knot": ([0.95, -0.6, 0.3], [0.6, 0, -0.03]),
        }
    )
    scene.append(rod_object("rod", rod))
    add_target(
        scene, rod, quantities["target_position"], quantities["target_orientation"]
    )
    add_orientation(scene, rod, quantities["orientation"])

    dashboard = Dashboard("Knot")
    dashboard.add_text(
        "A controller leads one end of a soft rod around the rod, through the loop "
        "and back, which ties an overhand knot. Contact of the rod with itself holds "
        "the knot together. This is the "
        "[KnotCase example](https://github.com/GazzolaLab/PyElastica/tree/master/examples/KnotCase) "
        "of PyElastica."
        "\n\n"
        "The large arrows are the controller's target for the moving end: its position, "
        "and the directions of the normal (red), binormal (green) and tangent (blue) "
        "there. The small gray arrows are the binormal along the rod, which show how "
        "it twists."
    )
    dashboard.add_scene(scene, rod.times, title="Rod", width=7, height=460)
    dashboard.add_plot(
        make_figure(
            rod.times,
            {
                name.capitalize(): quantities[name]
                for name in ("twist", "writhe", "link")
            },
            "Turns",
        ),
        title="Topology of the knot",
        width=5,
        height=460,
        follow_time=True,
    )
    dashboard.add_text(
        "**Twist** is how much the rod turns about its own centerline, **writhe** is "
        "how much the centerline coils around itself, and **link** is their sum. "
        "Writhe and link are computed with both ends of the rod extended straight by "
        "its rest length, 1.2 m. Link and writhe drop by about 2 near 2.6 s, when the "
        "line extended from the moving end crosses the rod. From then on it is knotted."
    )
    return dashboard
