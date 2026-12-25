"""The antagonistic arm of Figure 5 of Tsai et al. (2026), with both kinds of muscle.

Recorded with _record.py.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from svt import Dashboard, Mesh

from interactive import (
    load_quantities,
    load_recording,
    make_figure,
    make_scene,
    rod_object,
)
from simulations.snake._scene import legend, rgb

HERE = Path(__file__).parent
CASES = {"monocoil": "Monocoiled", "supercoil": "Supercoiled"}
COLORS = {"monocoil": "#6a5fc1", "supercoil": "#1a9988"}
BICEPS, TRICEPS = "#d1342f", "#2f7fd1"  # as in Figure 5B
FOREARM = [0.80, 0.81, 0.83]
UPPER_ARM = [0.90, 0.91, 0.93]
CM = 100  # the scenes are in cm, the recordings in m
PIVOT = np.array([3.0, 0.0, 0.07])  # the elbow
TOP = 4.07  # where the upper ends of the muscles are fixed

# Figure 5E of the paper, read off the image with an error of about 0.1. The
# experiment has the ends of its error bar.
FIGURE_5E = {
    "monocoil": {"experiment": (9.8, 6.6, 12.9), "prediction": 6.9, "model": 7.5},
    "supercoil": {"experiment": (18.2, 15.2, 21.2), "prediction": 16.4, "model": 17.0},
}


def read_stl(path):
    """Return the corners of the triangles in a binary STL file, (n, 3, 3)."""
    triangle = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("", "<u2")])
    return np.fromfile(path, triangle, offset=84)["corners"].astype(float)


def forearm_object(times, position, directors):
    """Return the forearm, which moves as a rigid body."""
    corners = read_stl(HERE / "forearm.stl").reshape(-1, 3)  # mm
    corners -= (corners.min(axis=0) + corners.max(axis=0)) / 2
    corners = corners * CM / 1000 - position[0]

    def vertices(time):
        frame = np.abs(times - time).argmin()
        return position[frame][:, None] + directors[frame].T @ corners.T

    faces = np.arange(len(corners)).reshape(-1, 3).T
    forearm = Mesh("forearm", vertices=vertices, faces_indices=faces)
    forearm.color = FOREARM
    forearm.finish.ambient = 0.35
    forearm.finish.phong = 0
    return forearm


def make_arm(rods, quantities):
    scene = make_scene(
        {
            "Side": ([0, -14, 1.7], [0, 0, 1.7]),
            "Perspective": ([-7, -11.5, 5.5], [0.2, 0, 1.6]),
            "Muscles": ([3, -8.8, 2.0], [3, 0, 1.9]),
        },
        light=(-4, -20, 8),
    )
    for name, rod in rods.items():
        rod = replace(rod, position=rod.position * CM, radius=rod.radius * CM)
        color = BICEPS if name.startswith("biceps") else TRICEPS
        scene.append(rod_object(name, rod, rgb(color)))
    scene.append(
        forearm_object(
            rods["biceps_0"].times,
            quantities["forearm_position"] * CM,
            quantities["forearm_directors"],
        )
    )
    # Not simulated: the upper arm that the elbow and the muscles are fixed to
    behind = np.array([0, 0.9, 0])
    upper_arm = Mesh(
        "upper_arm",
        vertices=np.array(
            [
                PIVOT + behind + [x, 0, z]
                for x, z in [(-0.5, -0.5), (0.5, -0.5), (0.5, TOP), (-0.5, TOP)]
            ]
        ).T,
        faces_indices=np.array([[0, 1, 2], [0, 2, 3]]).T,
    )
    upper_arm.color = UPPER_ARM
    upper_arm.finish.ambient = 0.35
    upper_arm.finish.phong = 0
    scene.append(upper_arm)
    return scene


def load_curves(case):
    return json.loads((HERE / f"{case}_curves.json").read_text(encoding="utf-8"))


def crossing(curves):
    """Return the strain and stress where a passive and an inverted total curve cross."""
    passive, total = curves["passive"], curves["total"]
    contraction = -np.array(total["strain"])[::-1]
    strain = np.linspace(0, 25, 25001)
    rising = np.interp(strain, passive["strain"], passive["stress"])
    falling = np.interp(strain, contraction, total["stress"][::-1])
    i = np.abs(rising - falling).argmin()
    return strain[i], rising[i]


def curves_figure(curves):
    """Return Figure 5D: the curves whose crossing predicts the stroke."""
    figure = make_figure([], {}, "Stress (MPa)")
    dashes = {"passive": "solid", "total": "dash"}
    looks = {
        "measured": {"opacity": 1, "width": 1.5},
        "simulated": {"opacity": 0.45, "width": 4},
    }
    states = {"passive": "Passive", "total": "Active"}

    def add_line(x, y, name, color, state, source, **options):
        figure.add_scatter(
            x=x,
            y=y,
            name=name,
            mode="lines",
            opacity=looks[source]["opacity"],
            line={
                "color": color,
                "dash": dashes[state],
                "width": looks[source]["width"],
            },
            **options,
        )

    for case, name in CASES.items():
        for source in ("simulated", "measured"):
            for state, sign in {"passive": 1, "total": -1}.items():
                curve = curves[case][source][state]
                add_line(
                    sign * np.array(curve["strain"]),
                    curve["stress"],
                    f"{name}, {states[state].lower()}, {source}",
                    COLORS[case],
                    state,
                    source,
                    showlegend=False,
                )
        x, y = crossing(curves[case]["simulated"])
        figure.add_scatter(
            x=[x],
            y=[y],
            name=f"{name}, equilibrium of the simulated curves",
            mode="markers",
            marker={"color": COLORS[case], "size": 11},
            showlegend=False,
        )
    # One entry for each thing that color, dashes and width stand for
    for case, name in CASES.items():
        add_line([None], [None], name, COLORS[case], "passive", "measured")
    for state, name in states.items():
        label = f"{name} ({'solid' if state == 'passive' else 'dashed'})"
        add_line([None], [None], label, "#70757f", state, "measured")
    add_line([None], [None], "Measured (thin)", "#70757f", "passive", "measured")
    add_line([None], [None], "Simulated (thick)", "#70757f", "passive", "simulated")
    figure.update_layout(hovermode="closest", showlegend=True, legend_y=1.2)
    figure.update_xaxes(
        title="Stretch if passive, contraction if active (%)", range=[0, 27]
    )
    figure.update_yaxes(range=[0, 3.5])
    return figure


def strokes_figure(arm_strokes):
    """Return Figure 5E, with the stroke of the arm simulation as a fourth bar."""
    figure = make_figure([], {}, "Stroke (%)")
    sources = {
        "Experiment": ("experiment", ""),
        "Prediction from the measured curves": ("prediction", "/"),
        "Prediction from the simulated curves": ("model", "-"),
        "Arm simulation": (None, "x"),
    }
    for i, (name, (key, shape)) in enumerate(sources.items()):
        x = np.arange(len(CASES)) + 0.2 * (i - 1.5)
        values = [
            arm_strokes[case] if key is None else FIGURE_5E[case][key] for case in CASES
        ]
        tops, errors = values, None
        if key == "experiment":
            values, lows, tops = np.array(values).T
            errors = {
                "array": tops - values,
                "arrayminus": values - lows,
                "color": "#30343b",
            }
        figure.add_bar(
            x=x,
            y=values,
            error_y=errors,
            width=0.17,
            marker=bar_style(list(COLORS.values()), shape),
            hovertemplate=name + ": %{y:.1f} %<extra></extra>",
            showlegend=False,
        )
        # The legend is gray, since the color stands for the muscle
        figure.add_bar(
            x=[None], y=[None], marker=bar_style("#70757f", shape), name=name
        )
        for position, value, top in zip(x, values, tops):
            figure.add_annotation(
                x=position, y=top, text=f"{value:.1f}", showarrow=False, yshift=10
            )
    figure.update_layout(
        hovermode="closest", barmode="overlay", showlegend=True, legend_y=1.2
    )
    figure.update_xaxes(
        title=None, tickvals=list(range(len(CASES))), ticktext=list(CASES.values())
    )
    figure.update_yaxes(range=[0, 23])
    return figure


def bar_style(color, shape):
    return {
        "color": color,
        "line": {"color": color, "width": 1.5},
        "pattern": {
            "shape": shape,
            "fillmode": "replace",
            "size": 7,
            "solidity": 0.25,
        },
    }


def build():
    files = {case: HERE / f"{case}.npz" for case in CASES}
    quantities = {case: load_quantities(path) for case, path in files.items()}
    curves = {case: load_curves(case) for case in CASES}

    dashboard = Dashboard("Antagonistic Coiled Muscles")
    dashboard.add_text(INTRO)
    dashboard.add_component(
        legend({"Biceps, heated": BICEPS, "Triceps, passive": TRICEPS})
    )
    for case, name in CASES.items():
        rods = load_recording(files[case])
        dashboard.add_scene(
            make_arm(rods, quantities[case]),
            rods["biceps_0"].times,
            title=f"{name} muscles",
            height=440,
        )
    dashboard.add_plot(
        curves_figure(curves), title="Passive and active behavior", height=480
    )
    strokes = {case: 100 * quantities[case]["stroke"][-1] for case in CASES}
    dashboard.add_plot(strokes_figure(strokes), title="Antagonistic stroke", height=480)
    crossings = {
        f"{case}_crossing": crossing(curves[case]["simulated"])[0] for case in CASES
    }
    offsets = {f"{case}_offset": curves[case]["strain_offset"] for case in CASES}
    dashboard.add_text(RESULTS.format(**strokes, **crossings, **offsets))
    return dashboard


PAPER = (
    "[Tsai et al., *Hierarchical Artificial Muscle with Nonlinear Elasticity for "
    "Antagonistic and Cyclic Robotics*, Advanced Science "
    "(2026)](https://doi.org/10.1002/advs.202521604)"
)
CODE = "https://github.com/Ali-7800/coiled-muscle-modeling"

INTRO = (
    "Artificial muscles made of twisted nylon fibers contract when they are heated. "
    "The **monocoiled** muscle is one fiber wound into a coil. The **supercoiled** "
    "muscle is three thinner fibers, plied around each other and then coiled. Both have "
    "about the same amount of nylon."
    "\n\n"
    "Here each kind moves an arm, like the biceps and the triceps in our own. The "
    "biceps is heated from room temperature to 150 °C during the first 7 s and pulls "
    "the forearm up. This stretches the triceps, which stays cold, until the two "
    f"balance. The page follows Figure 5 of {PAPER}, and the simulations are those of "
    f"[its code]({CODE}). Play one arm and the other follows. The upper arm is only "
    "drawn, and the forearm turns about the pin in front of it."
)

RESULTS = (
    "**Passive and active behavior** (Figure 5D). A passive muscle is stretched at room "
    "temperature, and an active one is loaded while it is held at 150 °C. In balance, "
    "the biceps has shortened as much as the triceps has stretched, and both carry the "
    "same stress, so the curves cross at the stroke to expect. The supercoiled muscle is "
    "soft at first and then stiffens, a J-shaped curve like that of real muscles. It "
    "resists the biceps less, and so the curves cross at {supercoil_crossing:.1f} % and "
    "not at {monocoil_crossing:.1f} %. The stress is the force divided by the cross "
    "section of the nylon."
    "\n\n"
    "**Antagonistic stroke** (Figure 5E). The stroke is how far the biceps lifts the "
    "forearm where it is attached, over the length of the muscle. The first three bars "
    "are read off the figure in the paper, to about 0.1 %: the experiment with its error "
    "bar, and the crossings of the measured and of the simulated curves. "
    "The curves were simulated again for the first plot, so their crossings differ "
    "slightly from the third bar. The fourth bar is the end of the two "
    "simulations above, {monocoil:.1f} % and {supercoil:.1f} %."
    "\n\n"
    "The arms move further than the crossings predict, most of all the monocoiled one, "
    "which ends just above the error bar of the experiment. They are not set up like "
    "the curves. The active curves include the length that the muscle had crept before "
    "it was heated in the measurement, {monocoil_offset:.1f} % for the monocoiled and "
    "{supercoil_offset:.1f} % for the supercoiled muscle, and the arms do not. The "
    "muscles of the arms are 40 mm long and those of the simulated curves 10 mm, and the "
    "monocoiled triceps has a 3 % wider coil and a 3 % thinner fiber. The forearm also "
    "has weight. After 10 s the supercoiled arm still rises slowly, by about 0.3 % in "
    "the last second."
)
