"""Figure 4 of the paper: a policy learned on flat ground, used on uneven asphalt.

Recorded with _record.py.
"""

from pathlib import Path

import numpy as np
from svt import Dashboard

from interactive import (
    load_gltf,
    load_quantities,
    load_recording,
    make_scene,
    rod_object,
)
from simulations.snake._scene import (
    BLUE,
    H_RAISE,
    LENGTH,
    PAPER,
    RED,
    legend,
    path_object,
    rgb,
    target_object,
    threshold_figure,
)

ASSETS = Path(__file__).parents[2] / "assets"
START = np.array([-0.8, -3.0])  # where the paper's coordinates start
TARGET = START + LENGTH * np.array([-3, -3])
SNAKES = {
    "adapted": ("With policy adaptation (raises its head)", BLUE),
    "original": ("Original anisotropic policy", RED),
}


def make_terrain():
    asphalt = load_gltf(
        ASSETS / "asphalt" / "scene.gltf",
        "asphalt",
        scale=0.30412525928850676,
        orientation=[[1, 0, 0], [0, 0, 1], [0, 1, 0]],
        position=[0, 0, -0.20624528171383444],
    )
    for mesh in asphalt:
        mesh.finish.ambient = 0.35
        mesh.finish.phong = 0
    return asphalt


def build():
    recording = Path(__file__).with_suffix(".npz")
    rods = load_recording(recording)
    quantities = load_quantities(recording)
    adapted = rods["adapted"]

    window = np.ones(21) / 21
    center = np.pad(adapted.position.mean(axis=2), ((10, 10), (0, 0)), mode="edge")
    center = np.stack([np.convolve(axis, window, "valid") for axis in center.T], axis=1)
    scene = make_scene(
        {
            "Overview": ([-6.8, -11.2, 9.6], [-1.6, -2.7, 0]),
            "Follow the adapted snake": (
                lambda time: center[adapted.frame(time)] + [-0.9, -1.1, 0.7],
                lambda time: center[adapted.frame(time)],
            ),
            "Top": ([-0.9, -3.01, 9], [-0.9, -3, 0]),
        },
        light=(-6, -9, 12),
    )
    for mesh in make_terrain():
        scene.append(mesh)
    scene.append(target_object([*TARGET, 0.05]))
    for name, (_, color) in SNAKES.items():
        scene.append(path_object(f"path_{name}", rods[name], rgb(color), 0.005))
        scene.append(rod_object(name, rods[name], rgb(color)))

    dashboard = Dashboard("Policy Adaptation on Asphalt")
    dashboard.add_text(TEXT)
    dashboard.add_component(legend(dict(SNAKES.values())))
    dashboard.add_scene(scene, adapted.times, title="Snakes", width=12, height=560)
    for name, (label, color) in SNAKES.items():
        figure = threshold_figure(
            adapted.times,
            {"H<sub>1</sub>": (quantities[f"{name}_H"][:, 0], color)},
            {"H<sub>r</sub>": (H_RAISE, "#30343b")},
            raised=quantities[f"{name}_raised"],
        )
        figure.update_xaxes(range=[0, adapted.times[-1]])
        figure.update_yaxes(range=[0, 0.7])
        dashboard.add_plot(
            figure,
            title=f"Oscillator output: {label[0].lower()}{label[1:]}",
            height=320,
            follow_time=True,
        )
    dashboard.add_text(
        "H₁ is the mean size of the lateral force that the oscillators of the snake "
        f"estimate, over the last undulation. Hᵣ = {H_RAISE} N is the "
        "threshold below which the adapted snake raises its head, from the sixth "
        "undulation on. The undulations with a raised head are shaded. The original snake does not use it."
        "\n\nTerrain model: "
        "[Cracked asphalt with gravel low poly - free](https://sketchfab.com/3d-models/"
        "cracked-asphalt-with-gravel-low-poly-free-13cd8e2f9e3245749980e46d58b6db8c) by "
        "B. Scans, under [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/)."
    )
    return dashboard


TEXT = (
    "Both snakes follow the anisotropic policy, which was learned on flat ground, to "
    "the same target on uneven asphalt. Bumps and cracks lift parts of the body off the "
    "ground, so the snakes lose grip and turn too little. One of the snakes notices this "
    "from what its oscillators sense, and then raises its head. Less of its body touches "
    "the ground, and it turns more sharply. The other snake leaves the terrain after "
    "23 s, where its simulation ends. The two are separate simulations, shown together."
    f"\n\nThis is the case of Figure 4a, target 1, in {PAPER}."
)
