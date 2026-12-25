import importlib

import numpy as np
import plotly.graph_objects as go
import pytest
from dash import dcc
from svt import Dashboard, Scene, Sphere

import build
from interactive import (
    Rod,
    arrow_objects,
    export_dashboard,
    load_gltf,
    load_quantities,
    load_recording,
    save_recording,
)
from simulations.snake._scene import (
    disk,
    per_step,
    square_around_disk,
    threshold_figure,
)


def test_recording_round_trip(tmp_path):
    times = np.linspace(0, 1, 5)
    position = np.random.default_rng(0).random((5, 3, 7))
    radius = np.full((5, 7), 0.1)
    save_recording(tmp_path / "case.npz", times, {"a_rod": (position, radius)})
    rod = load_recording(tmp_path / "case.npz")["a_rod"]
    np.testing.assert_array_equal(rod.times, times)
    np.testing.assert_allclose(rod.position, position, atol=1e-6)
    np.testing.assert_allclose(rod.radius, radius, atol=1e-6)
    assert rod.frame(0.3) == 1


def test_recording_keeps_quantities_apart_from_rods(tmp_path):
    path = tmp_path / "case.npz"
    rods = {"rod": (np.zeros((2, 3, 7)), np.ones((2, 7)))}
    save_recording(path, [0, 1], rods, {"link": [0.5, -2]})
    assert list(load_recording(path)) == ["rod"]
    np.testing.assert_array_equal(load_quantities(path)["link"], [0.5, -2])
    with pytest.raises(ValueError, match="link"):
        save_recording(path, [0, 1], rods, {"link": [0.5]})


def test_arrow_reaches_from_start_to_tip():
    shaft, head = arrow_objects(
        "arrow",
        lambda t: np.array([t, 0, 0]),
        lambda t: np.array([0, 0, 2]),
        [1, 0, 0],
        0.1,
    )
    np.testing.assert_allclose(shaft.start_position(3), [3, 0, 0])
    np.testing.assert_allclose(shaft.end_position(3), head.base_position(3))
    np.testing.assert_allclose(head.cap_position(3), [3, 0, 2])


def test_recording_rejects_element_radii(tmp_path):
    with pytest.raises(ValueError, match="n_points"):
        save_recording(
            tmp_path / "case.npz",
            [0, 1],
            {"rod": (np.zeros((2, 3, 7)), np.zeros((2, 6)))},
        )


@pytest.mark.parametrize("reflect", [1, -1])
def test_gltf_placement_keeps_normals_and_faces_consistent(reflect):
    path = build.ROOT / "assets" / "gravel" / "scene.gltf"
    original = load_gltf(path, "gravel")[0]
    orientation = np.diag([1, 1, reflect])
    placed = load_gltf(path, "gravel", 2, orientation, [1, 2, 3])[0]
    np.testing.assert_allclose(
        placed.vertices(0).T,
        2 * original.vertices(0).T @ orientation + [1, 2, 3],
        atol=1e-5,
    )
    corners = placed.vertices(0)[:, placed.faces_indices(0).astype(int)]
    across = np.cross(
        corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0], axis=0
    )
    normals = placed.vertex_normals(0)[:, placed.faces_indices(0)[0].astype(int)]
    assert ((across * normals).sum(axis=0) > 0).mean() > 0.95


def test_export_writes_a_page_without_server(tmp_path):
    scene = Scene()
    scene.append(Sphere("ball", position=[0, 0, 0], radius=1))
    dashboard = Dashboard("Balls & more")
    dashboard.add_text("Some **bold** text")
    dashboard.add_scene(scene, [0, 1], title="Ball")
    figure = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], name="</script>"))
    dashboard.add_plot(figure, follow_time=True, time_scale=2)

    path = tmp_path / "pages" / "ball.html"
    path.parent.mkdir()
    export_dashboard(dashboard, path, tmp_path / "shared", tmp_path / "index.html")
    page = path.read_text(encoding="utf-8")
    assert "<h1>Balls &amp; more</h1>" in page
    assert "<strong>bold</strong>" in page
    assert 'src="ball_files/0.html"' in page and "/svt-files/" not in page
    assert 'data-time-scale="2"' in page or 'data-time-scale="2.0"' in page
    assert page.count("</script>") == 3  # two shared scripts and the plot
    assert 'href="../index.html"' in page and 'src="../shared/dashboard.js"' in page
    assert "Ball" in (tmp_path / "pages" / "ball_files" / "0.html").read_text("utf-8")


def test_export_rejects_components_that_need_a_server(tmp_path):
    dashboard = Dashboard("Controls")
    dashboard.add_component(dcc.Dropdown(["a", "b"]))
    with pytest.raises(TypeError, match="Dropdown"):
        export_dashboard(dashboard, tmp_path / "a.html", tmp_path, tmp_path / "i.html")


@pytest.mark.parametrize("name", build.SIMULATIONS)
def test_every_simulation_is_built_and_listed(name):
    page = build.ROOT / "simulations" / f"{name}.html"
    assert page.exists() and page.with_suffix(".py").exists()
    index = (build.ROOT / "index.html").read_text(encoding="utf-8")
    assert f'href="simulations/{name}.html"' in index


def test_sensed_values_are_shown_once_per_undulation():
    times = np.linspace(0, 3.5, 36)
    values = np.floor(times + 1e-6)  # held from each update to the next
    values[times < 0.99] = np.nan  # nothing was sensed yet
    values[times > 2.51] = np.nan  # the snake has arrived
    steps, shown = per_step(times, values)
    np.testing.assert_allclose(steps, [1, 2])
    np.testing.assert_allclose(shown, [1, 2])


def test_raised_head_is_shaded():
    times = np.arange(5.0)
    figure = threshold_figure(
        times, {"H": (times, "#000000")}, {"T": (2, "#000000")}, [0, 1, 1, 0, np.nan]
    )
    shaded = [shape for shape in figure.layout.shapes if shape.type == "rect"]
    assert [(shape.x0, shape.x1) for shape in shaded] == [(1, 3)]


def test_square_around_disk_leaves_a_hole_for_the_disk():
    corners, faces = square_around_disk(2, 1)
    a, b, c = corners[np.array(faces).T]
    areas = np.cross(b - a, c - a)[:, 2] / 2
    x, y, _ = np.array(disk(1)).T
    hole = (x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2
    assert (areas > 0).all()  # none is flipped, so none overlap
    np.testing.assert_allclose(areas.sum() + hole, 16)


def test_line_on_surface_stays_on_the_surface_of_a_twisted_rod():
    module = importlib.import_module("simulations.self-contact.solenoid_and_plectoneme")
    n_elements = 40
    position = np.zeros((1, 3, n_elements + 1))
    position[0, 1] = np.linspace(0, 1, n_elements + 1)
    rod = Rod(np.zeros(1), position, np.full((1, n_elements + 1), 0.1))
    angle = np.arange(n_elements)  # radians, almost 60 degrees per element
    normal = np.array([[np.cos(angle), np.zeros(n_elements), np.sin(angle)]])
    x, y, z = module.line_on_surface(rod, normal).position[0]
    np.testing.assert_allclose(np.hypot(x, z), 0.1)
    np.testing.assert_allclose(y[[0, -1]], [0.5 / n_elements, 1 - 0.5 / n_elements])


def test_curvature_of_a_circle_is_one_over_its_radius():
    module = importlib.import_module("simulations.snake.continuum_and_muscular")
    angle = np.linspace(0, 1, 101)
    circle = np.array([[2 * np.cos(angle), 2 * np.sin(angle), 0 * angle]])
    body = Rod(np.zeros(1), circle, np.full((1, 101), 0.1))
    values, along = module.curvature(body)  # turns left
    np.testing.assert_allclose(values, 0.5, rtol=1e-3)
    np.testing.assert_allclose(along[[0, -1]], [0.01, 0.99])


def antagonistic_arm():
    return importlib.import_module("simulations.antagonistic-muscles.antagonistic_arm")


def test_crossing_of_passive_and_total_curves():
    curves = {
        "passive": {"strain": [0, 20], "stress": [0, 4]},
        "total": {"strain": [-24, -4], "stress": [0, 4]},
    }
    np.testing.assert_allclose(antagonistic_arm().crossing(curves), [12, 2.4], 1e-3)


@pytest.mark.parametrize("case", ["monocoil", "supercoil"])
def test_muscles_stay_attached_to_the_forearm(case):
    path = antagonistic_arm().HERE / f"{case}.npz"
    rods, quantities = load_recording(path), load_quantities(path)
    position = quantities["forearm_position"]
    directors = quantities["forearm_directors"]
    for muscle in ("biceps", "triceps"):
        fibers = [rod for name, rod in rods.items() if name.startswith(muscle)]
        end = np.mean([rod.position[..., 0] for rod in fibers], axis=0)
        in_forearm = np.einsum("tij,tj->ti", directors, end - position)
        # During the first frame, the joint pulls the end of the coil onto its axis
        drift = in_forearm[1:] - in_forearm[1]
        assert np.abs(drift).max() < 3e-4  # m, less than the radius of a fiber
