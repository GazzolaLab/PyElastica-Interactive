"""Runs the antagonistic arm of Figure 5 of Tsai et al. (2026) and records it.

The arm and the curves are the examples of the paper's repository, with their own
parameters. Clone it next to this repository, and from the root of this one run:

git clone https://github.com/Ali-7800/coiled-muscle-modeling ../coiled-muscle-modeling
git -C ../coiled-muscle-modeling checkout f0d3ffc377cd055a6b12757f989a85dd73dc90b3
uv run --no-dev --project ../coiled-muscle-modeling \
    python simulations/antagonistic-muscles/_record.py ../coiled-muscle-modeling \
    arm monocoil

and the same with `arm supercoil`, `curves monocoil` and `curves supercoil`. The
monocoil takes a few minutes. The supercoil takes about half an hour for the arm, and
over an hour of processor time for the curves, which use all processors.
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
FRAME_STEP = 2  # the arm is saved 20 times per second, and moves slowly
FORCES = 9  # per curve. Every other one is a force of the example, with --points 5


def on_nodes(radius):
    """Interpolate radii of elements, (n_frames, n_elements), to the nodes."""
    ends = radius[:, :1], radius[:, -1:]
    return np.hstack([ends[0], (radius[:, 1:] + radius[:, :-1]) / 2, ends[1]])


def record_arm(name):
    from antagonistic_arm import DIRECTION, make_muscles, simulate_arm
    from coiled_muscle_modeling import muscle_force, muscle_strain

    from interactive.recording import save_recording

    (analysis, rendering, forearm), stroke = simulate_arm(name)
    every = slice(None, None, FRAME_STEP)
    rods = {}
    quantities = {
        "stroke": stroke[every],
        "forearm_position": np.array(forearm["position"])[every, :, 0],
        "forearm_directors": np.array(forearm["directors"])[every, ..., 0],
    }
    for muscle, base, data, fibers in zip(
        ("biceps", "triceps"), make_muscles(name), analysis, rendering
    ):
        for i, fiber in enumerate(fibers):
            rods[f"{muscle}_{i}"] = (
                np.array(fiber["position"])[every],
                on_nodes(np.array(fiber["radius"]))[every],
            )
        scale = base.sim_settings.E_scale
        quantities[f"{muscle}_strain"] = muscle_strain(data, DIRECTION)[every]
        quantities[f"{muscle}_force"] = muscle_force(data, DIRECTION, scale)[every]
    times = np.array(forearm["time"])[every]
    save_recording(HERE / f"{name}.npz", times, rods, quantities)
    print(f"Stroke of the {name} arm: {100 * stroke[-1]:.2f} %")


def simulate_point(name, heated, i):
    """Return the strain (%) and the stress (MPa) of one point of a curve."""
    import curve_common
    from coiled_muscle_modeling import simulate_isobaric_curve
    from equilibrium_stroke import strain_and_stress

    arguments = argparse.Namespace(muscle=name, points=FORCES, final_time=10.0)

    def simulate_one(muscle, settings, forces, **options):
        force = forces[i : i + 1]
        return simulate_isobaric_curve(muscle, settings, forces=force, **options)

    curve_common.simulate_isobaric_curve = simulate_one
    _, curve = curve_common.simulate(arguments, heated)
    strain, stress = strain_and_stress(curve)
    return float(strain[0]), float(stress[0])


def record_curves(name):
    from curve_common import make_muscle
    from equilibrium_stroke import strain_and_stress

    muscle = make_muscle(name, heated=True)
    with ProcessPoolExecutor() as pool:
        simulated = {
            state: [pool.submit(simulate_point, name, heated, i) for i in range(FORCES)]
            for state, heated in (("passive", False), ("total", True))
        }
        simulated = {
            state: np.array([point.result() for point in points]).T
            for state, points in simulated.items()
        }
    measured = {
        "passive": strain_and_stress(muscle.experimental_passive_curve()),
        "total": strain_and_stress(muscle.experimental_active_curve()),
    }

    def to_lists(curves):
        return {
            state: {
                "strain": np.round(strain, 4).tolist(),
                "stress": np.round(stress, 4).tolist(),
            }
            for state, (strain, stress) in curves.items()
        }

    curves = {
        "simulated": to_lists(simulated),
        "measured": to_lists(measured),
        # included in the strain of the simulated total curve
        "strain_offset": 100 * muscle.post_passive_strain,
    }
    path = HERE / f"{name}_curves.json"
    path.write_text(json.dumps(curves, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repository", type=Path)
    parser.add_argument("what", choices=["arm", "curves"])
    parser.add_argument("muscle", choices=["monocoil", "supercoil"])
    args = parser.parse_args()
    sys.path.insert(0, str(args.repository.resolve() / "examples" / "figure_5"))
    {"arm": record_arm, "curves": record_curves}[args.what](args.muscle)
