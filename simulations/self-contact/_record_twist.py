"""Runs PyElastica's SolenoidsCase and PlectonemesCase examples and records them.

The examples are run as they are, and their own link, writhe and twist are saved.
The solenoid takes about 45 minutes, and the plectoneme two hours.
solenoid.npz and plectoneme.npz were recorded with PyElastica 920d29d. From the root
of this repository, and the same with SolenoidsCase/solenoid_case.py:

git clone https://github.com/GazzolaLab/PyElastica ../PyElastica
git -C ../PyElastica checkout 920d29d62a9ad72f06d4941f7902eff92ef42287
uv run --python 3.11 --with ../PyElastica \
    python simulations/self-contact/_record_twist.py \
    ../PyElastica/examples/RodContactCase/RodSelfContact/PlectonemesCase/plectoneme_case.py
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

EVERY = 2  # of the 20 frames a second that the examples record


def main(example):
    # Skip the videos of the examples, which need ffmpeg, and their plot
    plots = types.ModuleType("post_processing")
    plots.plot_video_with_surface = lambda *args, **kwargs: None
    plots.plot_link_writhe_twist = lambda *args, **kwargs: None
    sys.modules["post_processing"] = plots
    with tempfile.TemporaryDirectory() as directory:
        os.chdir(directory)  # the examples save their data where they run
        result = runpy.run_path(str(example), run_name="__main__")

    radius = result["radius_history"]  # one for each element
    node_radius = np.empty((radius.shape[0], radius.shape[1] + 1))
    node_radius[:, 1:-1] = (radius[:, 1:] + radius[:, :-1]) / 2
    node_radius[:, [0, -1]] = radius[:, [0, -1]]
    quantities = {name: result[f"total_{name}"] for name in ("twist", "writhe", "link")}
    quantities["normal"] = result["normal_history"]
    save_recording(
        Path(__file__).resolve().with_name(example.stem.removesuffix("_case") + ".npz"),
        result["time"][::EVERY],
        {"rod": (result["position_history"][::EVERY], node_radius[::EVERY])},
        {name: values[::EVERY] for name, values in quantities.items()},
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Give the path of solenoid_case.py or plectoneme_case.py")
    main(Path(sys.argv[1]).resolve())
