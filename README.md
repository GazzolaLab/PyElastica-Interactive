# PyElastica-Interactive

Interactive dashboards of [PyElastica](https://github.com/GazzolaLab/PyElastica) simulations, built with [SVT](https://github.com/Ali-7800/SVT).

**[Open the simulations](https://gazzolalab.github.io/PyElastica-Interactive/index.html)**

## Structure

```
build.py                 builds the pages and lists the simulations in the index
interactive/             shared code: recordings, scene and plot style, terrain, export
simulations/<group>/
    <name>.py            defines the dashboard
    <name>.npz           recorded simulation
    <name>.html          built page, with its scenes in <name>_files/
assets/                  terrain models, and the styles and scripts of the site
index.html               built list of all simulations
```

The website serves the files in this repository as they are, so commit the built pages too.

## Building

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
uv run python build.py                           # build everything
uv run python build.py snake/sand_and_gravel     # build one page
uv run python build.py --serve self-contact/knot  # try one as a live SVT dashboard
uv run pytest                                    # run the tests
```

Open `index.html` to see the result. No server is needed.

## Adding a simulation

1. Record it in a PyElastica callback, and save the result with `save_recording`:

   ```python
   from interactive import save_recording

   # position: (n_frames, 3, n_nodes), radius: (n_frames, n_nodes)
   save_recording("simulations/my_group/my_case.npz", times, {"rod": (position, radius)})
   ```

   PyElastica stores one radius per element, so interpolate it to the nodes first. A file can hold several rods. Other quantities over time, such as an energy, go in the optional `quantities`, and `load_quantities` reads them.

2. Write `simulations/my_group/my_case.py` with a function `build` that returns an `svt.Dashboard`. `simulations/self-contact/knot.py` is a short example. Code that several simulations share goes in a file whose name starts with an underscore.

3. Add `my_group/my_case` to `SECTIONS` in `build.py`, and build.

`svt.Dashboard` normally needs a running Python server. `interactive/export.py` writes the same page as plain files, so scenes, plotly and matplotlib plots, images and Markdown text work on the website, but LaTeX and Dash callbacks do not.

## Recording the knot again

The knot is PyElastica's own [KnotCase](https://github.com/GazzolaLab/PyElastica/tree/master/examples/KnotCase) example. `simulations/self-contact/_record_knot.py` runs that example as it is and saves its results. The command is at the top of the file. Then build `self-contact/knot`.

## Recording the solenoid and the plectoneme again

These are PyElastica's own [SolenoidsCase and PlectonemesCase](https://github.com/GazzolaLab/PyElastica/tree/master/examples/RodContactCase/RodSelfContact) examples. `simulations/self-contact/_record_twist.py` runs them as they are and saves their results. The command is at the top of the file. Then build `self-contact/solenoid_and_plectoneme`.

## Recording the snakes again

The pages under Snake Learning show the cases of [Zhang et al., Advanced Science (2026)](https://doi.org/10.1002/advs.79286). `simulations/snake/_record.py` runs them with the code and the learned policies of the paper, from [SnakeLearning](https://github.com/GazzolaLab/SnakeLearning). The commands are at the top of the file. Its cases are:

| Case | Page | Figure |
| --- | --- | --- |
| `homogeneous` | `snake/homogeneous` | 2f |
| `court_I` to `court_IV` | `snake/courts` | 3 |
| `asphalt` | `snake/asphalt` | 4a, target 1 |
| `sand_and_gravel` | `snake/sand_and_gravel` | 5, with stiffer gravel and another target |

## Recording the continuum and muscular snakes again

These are PyElastica's own [ContinuumSnakeCase](https://github.com/GazzolaLab/PyElastica/tree/master/examples/ContinuumSnakeCase) and [MuscularSnake](https://github.com/GazzolaLab/PyElastica/tree/master/examples/MuscularSnake) examples. `simulations/snake/_record_examples.py` runs them with their own parameters and saves their results. The command is at the top of the file. Then build `snake/continuum_and_muscular`.

## Recording the antagonistic muscles again

The arms are those of Figure 5 of [Tsai et al., Advanced Science (2026)](https://doi.org/10.1002/advs.202521604). `simulations/antagonistic-muscles/_record.py` runs the examples of the paper's repository, [coiled-muscle-modeling](https://github.com/Ali-7800/coiled-muscle-modeling), with their own parameters. It records the arm with either kind of muscle, and the passive and active curves. The commands are at the top of the file. Then build `antagonistic-muscles/antagonistic_arm`. `forearm.stl` and the measured curves are from the same repository, and the paper's strokes in the bar chart are read off its Figure 5E.

## Updating SVT

The version of SVT is the commit in `pyproject.toml`. Change it, run `uv lock`, and build all pages again.

## Credits

The terrain models are by Jukka Alander (gravel), valentinaferal (sand) and B. Scans (asphalt), under CC BY 4.0. See `license.txt` in the folder of each in `assets`.
