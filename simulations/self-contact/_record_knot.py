"""Runs PyElastica's KnotCase example and records it in knot.npz.

The example is run as it is, so the knot here follows the one in PyElastica.
knot.npz was recorded with PyElastica 920d29d. From the root of this repository:

git clone https://github.com/GazzolaLab/PyElastica ../PyElastica
git -C ../PyElastica checkout 920d29d62a9ad72f06d4941f7902eff92ef42287
uv run --python 3.11 --with ../PyElastica --with matplotlib \
    python simulations/self-contact/_record_knot.py ../PyElastica/examples/KnotCase
"""

import runpy
import sys
import types
from pathlib import Path

import matplotlib
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2]))
from interactive import save_recording


def main(example):
    matplotlib.use("Agg")  # the example shows a plot at the end
    # Skip the video of the example, which needs ffmpeg
    video = types.ModuleType("knot_visualization")
    video.plot_video3D = lambda *args, **kwargs: None
    sys.modules["knot_visualization"] = video
    sys.path.insert(0, str(example))  # for the example's knot_forcing.py
    result = runpy.run_path(
        str(example / "run_knot_simulation.py"), run_name="__main__"
    )

    history = result["recorded_history"]
    radius = np.asarray(history["radius"])  # one for each element
    node_radius = np.empty((radius.shape[0], radius.shape[1] + 1))
    node_radius[:, 1:-1] = (radius[:, 1:] + radius[:, :-1]) / 2
    node_radius[:, [0, -1]] = radius[:, [0, -1]]
    # The pose that the controller leads the moving end to
    target = [result["base_target"](time, None) for time in history["time"]]
    quantities = {name: result[f"total_{name}"] for name in ("twist", "writhe", "link")}
    quantities["orientation"] = history["orientation"]
    quantities["target_position"] = [position for position, _ in target]
    quantities["target_orientation"] = [orientation for _, orientation in target]
    save_recording(
        Path(__file__).with_name("knot.npz"),
        history["time"],
        {"rod": (np.asarray(history["position"]), node_radius)},
        quantities,
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Give the path of PyElastica's examples/KnotCase folder")
    main(Path(sys.argv[1]))
