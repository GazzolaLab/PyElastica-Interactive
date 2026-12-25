"""Figure 5 of the paper: a snake that crosses sand and gravel to reach a target.

Recorded with _record.py.
"""

from pathlib import Path

import numpy as np
from svt import Dashboard, Sphere

from interactive import (
    load_gltf,
    load_quantities,
    load_recording,
    make_figure,
    make_scene,
    rod_object,
)
from simulations.snake._scene import (
    BLUE,
    H_ISOTROPIC,
    H_RAISE,
    H_SWITCH,
    PAPER,
    threshold_figure,
)

ASSETS = Path(__file__).parents[2] / "assets"
TARGET = np.array([2.6, -0.6, -0.08])
HALF = np.sqrt(0.5)


def make_terrain():
    gravel = load_gltf(
        ASSETS / "gravel" / "scene.gltf",
        "gravel",
        scale=0.7146525528104533,
        orientation=[[1, 0, 0], [0, 0, 1], [0, 1, 0]],
        position=[0, 0, -0.1893257474],
    )
    sand = load_gltf(
        ASSETS / "sand" / "scene.gltf",
        "sand",
        scale=0.05833333333333334,
        orientation=[[HALF, 0, HALF], [-HALF, 0, HALF], [0, 1, 0]],
        position=[0, 0, 0.18249559916666666],
        texture=ASSETS / "sand" / "textures" / "tex_u1_v1_baseColor.jpg",
    )
    for mesh in gravel + sand:
        mesh.finish.ambient = 0.35
        mesh.finish.phong = 0
    return gravel + sand


def build():
    recording = Path(__file__).with_suffix(".npz")
    snake = load_recording(recording)["snake"]
    quantities = load_quantities(recording)
    head = snake.position[:, :, -1]
    # The follow camera uses the mean over a few seconds, to not sway with the body
    window = np.ones(41) / 41
    center = np.pad(snake.position.mean(axis=2), ((20, 20), (0, 0)), mode="edge")
    center = np.stack([np.convolve(axis, window, "valid") for axis in center.T], axis=1)

    scene = make_scene(
        {
            "Overview": ([5.2, -4.4, 3.6], [1.3, -1.1, -0.2]),
            "Follow the snake": (
                lambda time: center[snake.frame(time)] + [1.1, -1.2, 1.0],
                lambda time: center[snake.frame(time)],
            ),
            "Top": ([0, 0.01, 9], [0, 0, 0]),
        }
    )
    for mesh in make_terrain():
        scene.append(mesh)
    target = Sphere("target", position=TARGET, radius=0.05)
    target.color = [1, 0, 0]
    target.finish.ambient = 0.4
    scene.append(target)
    scene.append(rod_object("snake", snake))

    dashboard = Dashboard("Sand and Gravel")
    dashboard.add_text(
        "A snake crosses gravel, with anisotropic friction, and sand, with isotropic "
        "friction, to reach the red target. It uses policies that were learned on flat "
        "ground, and picks and adapts them by what it senses. Lengths are in meters."
        f"\n\nThis is the terrain of Figure 5 in {PAPER}, with a "
        "target in the region of Figure 5e. The gravel is stiffer here than in the paper "
        "(10 instead of 1.5 kg/s², with a damping of 0.01 instead of 0.05 kg/s), so that "
        "the snake does not sink into it."
    )
    dashboard.add_scene(scene, snake.times, title="Snake", width=12, height=560)
    dashboard.add_plot(
        threshold_figure(
            snake.times,
            {"H<sub>1</sub>": (quantities["snake_H"][:, 0], BLUE)},
            {
                "H<sub>r</sub>": (H_RAISE, "#30343b"),
                "H<sub>s</sub>": (H_SWITCH, "#c8323c"),
                "H<sub>i</sub>": (H_ISOTROPIC, "#1a9988"),
            },
            raised=quantities["snake_raised"],
        ),
        title="Oscillator output",
        width=12,
        height=360,
        follow_time=True,
    )
    dashboard.add_text(
        "H₁ is the mean size of the lateral force that the oscillators of the snake "
        "estimate, over the last undulation. It is usually higher on gravel than on sand."
        f"\n\n- Below Hₛ = {H_SWITCH} N, the snake uses the isotropic policy, and "
        "above it the anisotropic one."
        f"\n- Between Hₛ and Hᵣ = {H_RAISE} N, it also raises its head, which helps "
        "it turn. These undulations are shaded."
        f"\n- Between Hᵢ = {H_ISOTROPIC} N and Hₛ, it lifts its body higher, which "
        "helps it climb from the sand onto the gravel."
    )
    dashboard.add_plot(
        make_figure(
            snake.times,
            {"Distance": np.linalg.norm(head - TARGET, axis=1)},
            "Distance",
        ),
        title="Distance from head to target",
        height=300,
        follow_time=True,
    )
    dashboard.add_plot(
        make_figure(snake.times, {"Height": head[:, 2]}, "Height"),
        title="Height of the head",
        height=300,
        follow_time=True,
    )
    dashboard.add_text(
        "Terrain models: "
        "[Gravel, mud and some dirt..](https://sketchfab.com/3d-models/"
        "gravel-mud-and-some-dirt-8316d995c5ff40d4a317145f7668bef3) by "
        "[Jukka Alander](https://sketchfab.com/kino) and "
        "[Sand](https://sketchfab.com/3d-models/"
        "sand-4b402daf74fd4cdaac574bf1a01e2227) by "
        "[valentinaferal](https://sketchfab.com/valentinaferal), both under "
        "[CC BY 4.0](http://creativecommons.org/licenses/by/4.0/)."
    )
    return dashboard
