"""The look that all simulations share."""

import numpy as np
import plotly.graph_objects as go
from svt import Cone, Cylinder, Scene, SphereSweep

UP = (0, 0, 1)  # PyElastica simulations here use z as the vertical axis
ROD_COLOR = (0x8F / 255, 0x86 / 255, 0xCC / 255)
PALETTE = ("#6a5fc1", "#d9622b", "#1a9988")


def make_scene(cameras, light=(4, -6, 12)):
    """Return a scene with a white background and a light that casts shadows.

    Parameters
    ----------
    cameras : dict
        Maps the name of each camera to its (location, look_at). Either can be a
        function of time. The first one is shown when the page opens.
    light : array_like
        Where the main light is.
    """
    scene = Scene()
    scene.background.color = [1, 1, 1, 0]
    for name, (location, look_at) in cameras.items():
        scene.add_camera(name, location=location, look_at=look_at, angle=45, sky=UP)
    scene.add_light(location=light, color=[0.9, 0.9, 0.9])
    # Brightens the sides that the main light does not reach
    fill = [-light[0], -light[1], light[2] / 2]
    scene.add_light(location=fill, color=[0.45, 0.45, 0.45], shadow=False)
    return scene


def rod_object(name, rod, color=ROD_COLOR, step=1):
    """Return a `Rod` as an object for a scene.

    `step` > 1 draws only every so many points, plus the last one, which keeps
    finely sampled rods smooth to play.
    """
    points = sorted(
        {*range(0, rod.position.shape[-1], step), rod.position.shape[-1] - 1}
    )
    sweep = SphereSweep(
        name,
        position=lambda time: rod.position[rod.frame(time)][:, points],
        radius=lambda time: rod.radius[rod.frame(time)][points],
    )
    sweep.color = list(color)
    sweep.finish.ambient = 0.35
    sweep.finish.specular = 0.2
    sweep.finish.phong = 0
    return sweep


def arrow_objects(name, start, vector, color, radius):
    """Return the shaft and the head of an arrow, as objects for a scene.

    `start` and `vector`, which goes from the start to the tip, are functions of
    time. `radius` is that of the shaft.
    """

    def neck(time):
        length = np.linalg.norm(vector(time))
        return start(time) + vector(time) * (1 - min(6 * radius / length, 0.5))

    shaft = Cylinder(f"{name}_shaft", start, neck, radius)
    head = Cone(
        f"{name}_head", neck, 2.5 * radius, lambda time: start(time) + vector(time), 0
    )
    for part in (shaft, head):
        part.color = list(color)
        part.finish.ambient = 0.35
        part.finish.specular = 0.2
        part.finish.phong = 0
    return [shaft, head]


def make_figure(times, curves, y_title):
    """Return a plotly figure of curves over time, for `Dashboard.add_plot`.

    `curves` maps the name of each curve to its values at `times`.
    """
    figure = go.Figure()
    for i, (name, values) in enumerate(curves.items()):
        color = PALETTE[i % len(PALETTE)]
        figure.add_scatter(x=times, y=values, name=name, line={"color": color})
    figure.update_layout(
        template="plotly_white",
        margin={"l": 60, "r": 20, "t": 30, "b": 50},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.12},
        showlegend=len(curves) > 1,
        xaxis_title="Time (s)",
        yaxis_title=y_title,
    )
    return figure
