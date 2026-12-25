"""Figure 2 of the paper: snakes on flat ground, with a policy learned for each friction.

Recorded with _record.py.
"""

from pathlib import Path

import numpy as np
from svt import Dashboard

from interactive import load_quantities, load_recording, make_scene, rod_object
from simulations.snake._scene import (
    ANISOTROPIC_GROUND,
    BLUE,
    LENGTH,
    PAPER,
    RED,
    duration,
    flat_mesh,
    grid_lines,
    legend,
    path_object,
    rectangle,
    rgb,
    sensing_figure,
    target_object,
)

TARGET = LENGTH * np.array([-3, -1])
COLORS = {"anisotropic": BLUE, "isotropic": RED}


def build():
    recording = Path(__file__).with_suffix(".npz")
    rods = load_recording(recording)
    quantities = load_quantities(recording)
    times = next(iter(rods.values())).times

    scene = make_scene(
        {
            "Perspective": ([-4.0, -3.7, 3.0], [-1.5, -0.35, 0]),
            "Top": ([-1.1, -0.01, 4.2], [-1.1, 0, 0]),
        }
    )
    half = 4 * LENGTH
    scene.append(
        flat_mesh("ground", rectangle(-half, half, -half, half), ANISOTROPIC_GROUND)
    )
    for line in grid_lines(half):
        scene.append(line)
    scene.append(target_object([*TARGET, 0.04], radius=0.04))
    for name, rod in rods.items():
        scene.append(path_object(f"path_{name}", rod, rgb(COLORS[name])))
        scene.append(rod_object(name, rod, rgb(COLORS[name])))

    arrival = {
        name: duration(quantities[f"{name}_estimate"][:, 0], times) for name in rods
    }
    dashboard = Dashboard("Homogeneous Surfaces")
    dashboard.add_text(
        "Two snakes start at the same place and head for the same target. One is on a "
        "surface with anisotropic friction, where sliding sideways takes 10 times the "
        "force of sliding forward, and slithers. The other is on a surface with "
        "isotropic friction, and sidewinds. Each follows the policy that was learned on "
        f"its surface. They arrive after {arrival['anisotropic']:.0f} s and "
        f"{arrival['isotropic']:.0f} s. The two are separate simulations, shown "
        "together. The grid lines are one snake length (0.8 m) apart."
        f"\n\nThis is the case of Figure 2f in {PAPER}."
    )
    dashboard.add_component(
        legend({f"{name.capitalize()} friction": COLORS[name] for name in rods})
    )
    dashboard.add_scene(scene, times, title="Snakes", width=12, height=520)
    for name in rods:
        for sensor, force in enumerate(("lateral", "vertical")):
            figure = sensing_figure(times, quantities, name, sensor, COLORS[name])
            # The same for both snakes. The landing at the start goes beyond it.
            figure.update_yaxes(range=[(-2, 2), (-1, 1)][sensor])
            dashboard.add_plot(
                figure,
                title=f"{name.capitalize()} friction: {force} force",
                height=300,
                follow_time=True,
            )
    dashboard.add_text(
        "The snake senses the net force on the middle fifth of its body, with noise. "
        "Two groups of 100 coupled oscillators filter the lateral and the "
        "vertical force. The policy gets H₁ and H₂, the mean of the size of each output "
        "over the last undulation, and picks the lift and the phase of the next one."
    )
    return dashboard
