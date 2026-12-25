"""Runs PyElastica's ContinuumSnakeCase and MuscularSnake examples and records them.

The parameters of the examples are used as they are. The continuum snake takes less
than a minute, and the muscular snake about 20. continuum.npz and muscular.npz were
recorded with PyElastica 7784690. From the root of this repository, and the same with
MuscularSnake/muscular_snake.py:

git clone https://github.com/GazzolaLab/PyElastica ../PyElastica
git -C ../PyElastica checkout 778469058b35ed5fe2807a2a65117024c364c1ce
uv run --python 3.11 --with ../PyElastica \
    python simulations/snake/_record_examples.py \
    ../PyElastica/examples/ContinuumSnakeCase/run-continuum-snake.py
"""

import os
import runpy
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2]))
from interactive import save_recording

MUSCLE_START = 12  # the first element of each muscle that contracts


def run(example):
    """Run an example without its plots and videos, which need ffmpeg."""
    skipped = lambda *args, **kwargs: None
    plots = types.ModuleType("plots")
    plots.plot_snake_velocity = plots.plot_curvature = skipped
    plots.plot_video = plots.plot_video_with_surface = skipped
    plots.compute_projected_velocity = lambda *args: [None] * 4
    sys.modules["continuum_snake_postprocessing"] = plots
    sys.modules["post_processing"] = plots
    with tempfile.TemporaryDirectory() as directory:
        os.chdir(directory)
        return runpy.run_path(str(example), run_name="__main__")


def on_nodes(radius):
    """Interpolate radii of elements, (n_frames, n_elements), to the nodes."""
    ends = radius[:, :1], radius[:, -1:]
    return np.hstack([ends[0], (radius[:, 1:] + radius[:, :-1]) / 2, ends[1]])


def record_continuum(example):
    result = run(example)
    history = result["pp_list"]
    every = slice(None, None, 4)  # 30 frames per undulation, like the other snake
    # The example has y up and goes along z. Turn it to z up, along x.
    turn = [2, 0, 1]
    position = np.array(history["position"])[every][:, turn]
    # The example does not record the radius. It hardly changes, so take that at rest.
    radius = 0.35 * 0.011
    position[:, 2] += radius  # its ground is one radius below zero
    return (
        np.array(history["time"])[every],
        {"body": (position, np.full(position[:, 0].shape, radius))},
        {"velocity": np.array(history["avg_velocity"])[every][:, turn]},
    )


def record_muscular(example):
    result = run(example)
    rods = {}
    for i, history in enumerate(result["post_processing_dict_list"]):
        name = f"muscle_{i - 1}" if i else "body"
        rods[name] = (
            np.array(history["position"]),
            on_nodes(np.array(history["radius"])),
        )
    body = result["post_processing_dict_list"][0]
    times = np.array(body["time"])
    # The pull of a muscle is the force on the node where its contracting part starts
    pulls = []
    for history in result["post_processing_forces_dict_list"]:
        force = np.array(history["external_forces"])[..., MUSCLE_START]
        pull = np.linalg.norm(force, axis=1)
        pulls.append(np.interp(times, history["time"], pull))
    quantities = {
        "velocity": np.array(body["avg_velocity"]),
        "muscle_force": np.array(pulls).T,
    }
    return times, rods, quantities


RECORDERS = {
    "run-continuum-snake.py": ("continuum", record_continuum),
    "muscular_snake.py": ("muscular", record_muscular),
}

if __name__ == "__main__":
    if len(sys.argv) != 2 or Path(sys.argv[1]).name not in RECORDERS:
        sys.exit(f"Give the path of {' or '.join(RECORDERS)}")
    example = Path(sys.argv[1]).resolve()
    name, recorder = RECORDERS[example.name]
    output = Path(__file__).resolve().with_name(f"{name}.npz")
    sys.path.insert(0, str(example.parent))  # for the muscle forces of the example
    save_recording(output, *recorder(example))
