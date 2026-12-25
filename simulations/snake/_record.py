"""Runs the cases of the Snake Learning paper and records them for the dashboards.

The physics, the policies and the sensing are those of the paper's repository,
https://github.com/GazzolaLab/SnakeLearning, at commit 0e5b1dc. That repository
switches between its cases by editing set_environment.py by hand. `EDITS` lists
those edits, and they are made in memory only. From the root of this repository:

git clone https://github.com/GazzolaLab/SnakeLearning ../SnakeLearning
git -C ../SnakeLearning checkout 0e5b1dcaf17bd84a1f0a8365cd7710758db6f9db
uv venv --python 3.10 ../snake-env
uv pip install --python ../snake-env numpy==1.22.4 numba==0.55.2 scipy==1.10.1 \
    pyelastica==0.3.1.post1 gymnasium==0.29.1 stable-baselines3==2.1.0 \
    torch==2.0.1 shapely==2.0.1 matplotlib==3.7.3 "setuptools<70"
../snake-env/bin/python simulations/snake/_record.py ../SnakeLearning CASE

At that commit, the policy of court I is a wrong copy, from another training. For the
four courts, give the right one, whose SHA-256 is `COURT_I_SHA256`, with
--court-I-policy FILE.

CASE is one of the keys of `CASES`. The contact with the 3D terrains is sensitive
to rounding, so another machine can give a somewhat different path.
"""

import argparse
import hashlib
import importlib.util
import io
import os
import sys
import types
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LENGTH = 0.8  # of the snake, the unit of length in the paper
FRAME = 0.1  # seconds
STEP = 1.0  # seconds between two actions, one undulation

COURT_I_SHA256 = "9d147c2fcaa0add4cb30725bdc8e889dc2d3f37cf666fcc1ccc45fa76c2c4f9f"

# Thresholds on H1, in N. The paper states H_S and H_R.
H_SWITCH = 0.375
H_RAISE = 0.4375

_CIRCLE = (
    "kinetic_mu_array=np.array([mu, 1.5 * mu, 1.0 * mu]),\n"
    "                    kinetic_mu_sideways_pattern=10.0 * mu,\n"
    "                    pattern_center=np.array([0.0, 0.0, 0.0]),\n"
    "                    pattern_radius=3.0*self.snake_length, \n"
)


def _pattern(kind, outside, inside, center, radius, axis=""):
    """Edit that sets the friction pattern of a court in Figure 3."""
    name = "HeterogeneousKineticCoulomb_3DTerrain_Interaction"
    call = (
        f"self.simulator.add_forcing_to(self.shearable_rod).using(\n{' ' * 20}{name},"
    )
    return [
        (call, call[:-1] + ("_Strip," if kind == "strip" else ",")),
        (
            _CIRCLE,
            f"kinetic_mu_array=np.array([mu, 1.5 * mu, {outside} * mu]),\n"
            f"                    kinetic_mu_sideways_pattern={inside} * mu,\n"
            f"                    pattern_center=np.array({center}),\n"
            f"                    pattern_radius={radius}*self.snake_length,\n"
            f"                    {axis}\n",
        ),
    ]


# Edits of set_environment.py for each terrain: (text, replacement)
EDITS = {
    "flat": [],
    "court_I": [],  # anisotropic disk in an isotropic court
    "court_II": _pattern("circle", 10.0, 1.0, "[0.0, 0.0, 0.0]", "3.0"),
    "court_III": _pattern(  # anisotropic strip along x
        "strip",
        1.0,
        10.0,
        "[[0.0, 0.0, 0.0]]",
        "np.array([3.0])",
        "pattern_axis=np.array([0]),",
    ),
    "court_IV": _pattern(  # two isotropic strips along y, from 1 to 3 lengths
        "strip",
        10.0,
        1.0,
        "[[-2*self.snake_length, 0.0, 0.0], [2*self.snake_length, 0.0, 0.0]]",
        "np.array([1.0, 1.0])",
        "pattern_axis=np.array([1, 1]),",
    ),
    "sand_and_gravel": [
        (
            '"3D_models/gravel-mud-and-some-dirt/source/model"',
            '"3D_models/GravelMud"',
        ),
        ("import_grid = True", "import_grid = False"),  # not in the repository
        # The paper has k=1.5 and nu=5e-2 for gravel. With these, the snake sinks into
        # the gravel here and gets stuck at the edge of the sand. The contact depends
        # on rounding, which differs between machines. These are the values for sand.
        ("k=1.5,  ", "k=1e1,  "),
        ("nu=5e-2,  ", "nu=1e-2,  "),
    ],
    "asphalt": [
        (
            '"3D_models/gravel-mud-and-some-dirt/source/model"',
            '"3D_models/Asphalt"',
        ),
        ("import_grid = True", "import_grid = False"),
        ("max_extent = 3.5          #3.0", "max_extent = 7.0"),
        ("max_z = 0.44,          #0.4", "max_z = 0.0,"),
        ("self.use_second_mesh = True", "self.use_second_mesh = False"),
        ("[0.8, -3.0, 0.1+base_radius]", "[-0.8, -3.0, -0.05+base_radius]"),
        ("k=1.5,  ", "k=5.0,  "),
        ("nu=5e-2,  ", "nu=5e-3,  "),
    ],
}

# The code divides the distance to the target, the first thing a policy gets, by 3
# lengths. The policies of the courts were trained with 5, which shows in the last
# observations of the training that their files hold: distances down to 0.06, the
# 0.3 lengths at which an episode ends.
DISTANCE_UNIT = {"court_I": 5, "court_II": 5, "court_III": 5, "court_IV": 5}

# Where the paper's coordinates start on each terrain
ORIGIN = {"asphalt": np.array([-0.8, -3.0])}


class Run:
    """One simulated snake.

    `policy` is "anisotropic", "isotropic", the court of a policy that was learned
    there, or "switch", which picks one of the first two from H1.
    """

    def __init__(
        self,
        terrain,
        target,
        policy,
        seconds,
        raise_head=False,
        amplify=False,
        seed=0,
    ):
        self.terrain = terrain
        self.target = target  # in snake lengths, as in the paper
        self.policy = policy
        self.seconds = seconds
        self.raise_head = raise_head
        self.amplify = amplify
        self.seed = seed  # of the noise in the oscillators


COURTS = {
    "court_I": (-5, -1.25),  # Figure 3a
    "court_II": (-5, -1.25),
    "court_III": (-1.25, -5),
    "court_IV": (-5, -1.25),
}

CASES = {
    "homogeneous": {
        name: Run("flat", (-3, -1), name, 40) for name in ("anisotropic", "isotropic")
    },
    "asphalt": {
        "original": Run("asphalt", (-3, -3), "anisotropic", 60),
        "adapted": Run("asphalt", (-3, -3), "anisotropic", 60, raise_head=True),
    },
    "sand_and_gravel": {
        "snake": Run(
            "sand_and_gravel",
            (3.25, -0.75),  # in the region of Figure 5e
            "switch",
            100,
            raise_head=True,
            amplify=True,
            seed=1,  # not every seed reaches the target
        )
    },
}
# With seed 0, the policy of court I just misses the target of Figure 3a on its own
# court. It reaches it with seeds 1 to 8.
for _court, _target in COURTS.items():
    CASES[_court] = {
        policy: Run(_court, _target, policy, 80, seed=2)
        for policy in ("switch", *COURTS)
    }


def load_environment(source, terrain):
    """Import set_environment.py with the edits for a terrain."""
    text = (source / "set_environment.py").read_text(encoding="utf-8")
    for old, new in EDITS[terrain]:
        # Some code is there twice, the second time commented out
        if old not in text:
            raise ValueError(f"set_environment.py has no {old!r}")
        text = text.replace(old, new, 1)
    module = types.ModuleType("set_environment")
    module.__file__ = str(source / "set_environment.py")
    sys.modules["set_environment"] = module  # other files import it
    exec(compile(text, module.__file__, "exec"), module.__dict__)
    return module.Environment


def load_policies(repository, policy, court_I_policy=None):
    from stable_baselines3 import PPO

    def load(folder, case, isotropic):
        name = (
            f"policy-PPO2-batchsize_16384-case_{case}-isotropic_{isotropic}"
            "-liftBounds_0.0n1.0-phaseBounds_0.0n1.0_10m"
        )
        path = repository / "dataset" / "main_text" / folder / name
        # The files have no .zip at the end, which `load` would add
        with open(path, "rb") as file:
            return PPO.load(file, device="cpu")

    homogeneous = {
        "anisotropic": lambda: load("homogeneous", 1, False),
        "isotropic": lambda: load("homogeneous", 1, True),
    }
    if policy == "switch":
        return {name: get() for name, get in homogeneous.items()}
    if policy in homogeneous:
        return {policy: homogeneous[policy]()}
    if policy == "court_I":
        content = Path(court_I_policy).read_bytes()
        if hashlib.sha256(content).hexdigest() != COURT_I_SHA256:
            raise ValueError(f"{court_I_policy} is not the policy of court I")
        return {policy: PPO.load(io.BytesIO(content), device="cpu")}
    return {policy: load(f"heterogeneous/{policy}", 3, False)}


def simulate(repository, run, court_I_policy=None):
    """Return the times, positions, radii and signals of a run."""
    source = repository / "SnakeTerrainRL"
    os.chdir(source)  # it finds the terrain models from there
    sys.path.insert(0, str(source))
    Environment = load_environment(source, run.terrain)
    policies = load_policies(repository, run.policy, court_I_policy)

    case = 1 if run.terrain == "flat" else 3 if "court" in run.terrain else 4
    target = LENGTH * np.array(run.target) + ORIGIN.get(run.terrain, 0)
    corner = 3 * LENGTH
    np.random.seed(run.seed)  # for the oscillators
    environment = Environment(
        final_time=run.seconds,
        num_steps_per_update=2000,
        COLLECT_DATA_FOR_POSTPROCESSING=True,
        target_position=[*target, 0],
        FPF_OPTION=True,
        FPF_COLLECT_DATA=True,
        USE_OBJ_PLANE=False,
        E=1e6,
        sim_dt=5.0e-4,
        n_elem=50,
        damping_constant=1e-1,
        case=case,
        boundary=[
            (-corner, corner),
            (corner, corner),
            (corner, -corner),
            (-corner, -corner),
        ],
        max_rate_of_change_of_activation=np.inf,
        rand_gen=np.random.default_rng(0),  # for random targets, which are not used
        fixed_target=True,
        isotropic=run.policy == "isotropic",
    )
    observation, _ = environment.reset()

    # The loop of policy-tester-switch-2-policies.py
    h1 = 1.0  # H1 as the policies get it, 4 * H1 - 1
    history = {"H": [], "isotropic": [], "raised": []}
    done, step = False, 0
    while not done:
        isotropic = run.policy == "isotropic"
        observation[0] *= 3 / DISTANCE_UNIT.get(run.policy, 3)
        if run.policy == "switch":
            isotropic = step > 3 and h1 < 0.5
            policy = policies["isotropic" if isotropic else "anisotropic"]
        else:
            policy = policies[run.policy]
        action, _ = policy.predict(observation, deterministic=True)
        # The paper's loop leaves out the lower bound where there is only one policy
        raised = run.raise_head and step > 5 and h1 < 0.75
        if run.policy == "switch":
            raised = raised and h1 >= 0.5
        if raised:
            action[0] += 100.0
        amplification = 1.0
        if run.amplify and h1 < 0.5:
            sigma = 0.15
            amplification += (
                3.0
                / (sigma * np.sqrt(2 * np.pi))
                * np.exp(-0.5 * ((h1 - 0.2) / sigma) ** 2)
            )
            action[0] *= amplification
        observation, _, done, _, _ = environment.step(action)
        h1 = observation[-2]
        history["H"].append((observation[-2:] + 1) / 4)
        history["isotropic"].append(isotropic)
        history["raised"].append(raised)
        step += 1

    rod = environment.post_processing_dict
    times = np.array(rod["time"])
    radius = np.array(rod["radius"])  # one for each element
    node_radius = np.empty((radius.shape[0], radius.shape[1] + 1))
    node_radius[:, 1:-1] = (radius[:, 1:] + radius[:, :-1]) / 2
    node_radius[:, [0, -1]] = radius[:, [0, -1]]

    recorder = environment.oscillators_recorder

    def at_frames(values):
        values = np.array(values)
        return np.stack([np.interp(times, recorder["time"], v) for v in values.T], 1)

    # What each step senses is known at its end, and used in the next one
    index = np.clip(((times + 1e-6) // STEP).astype(int), 0, step)
    history = {name: np.array(values, float) for name, values in history.items()}
    sensed = np.concatenate([np.full((1, 2), np.nan), history.pop("H")])
    signals = {
        "H": sensed[index],
        "force": at_frames(recorder["lateral_forces"]),
        "estimate": at_frames(recorder["h_bar"]),
        **{name: v[np.minimum(index, step - 1)] for name, v in history.items()},
    }
    head = np.linalg.norm(np.array(rod["position"])[-1, :2, -1] - target) / LENGTH
    print(f"{run.terrain} {run.policy}: {times[-1]:.1f} s, {head:.2f} L from target")
    return times, np.array(rod["position"]), node_radius, signals


def load_recording_module():
    # Not `import interactive`, which needs SVT and a newer NumPy
    path = HERE.parents[1] / "interactive" / "recording.py"
    spec = importlib.util.spec_from_file_location("recording", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["recording"] = module
    spec.loader.exec_module(module)
    return module


def hold(values, n_frames, still=True):
    """Extend values to n_frames, with the last ones or with NaN."""
    values = np.asarray(values, float)
    extra = np.repeat(values[-1:], n_frames - len(values), axis=0)
    return np.concatenate([values, extra if still else np.full_like(extra, np.nan)])


def record(repository, case, workers, court_I_policy=None):
    runs = CASES[case]
    # A new process for each run, as `simulate` replaces modules
    with Pool(workers, maxtasksperchild=1) as pool:
        arguments = [(repository, run, court_I_policy) for run in runs.values()]
        results = dict(zip(runs, pool.starmap(simulate, arguments, chunksize=1)))

    # A snake that has arrived, or left the terrain, waits for the others
    longest = max((result[0] for result in results.values()), key=len)
    n_frames = len(longest)
    rods, quantities = {}, {}
    for name, (times, position, radius, signals) in results.items():
        rods[name] = hold(position, n_frames), hold(radius, n_frames)
        for signal, values in signals.items():
            quantities[f"{name}_{signal}"] = hold(values, n_frames, still=False)
    load_recording_module().save_recording(
        HERE / f"{case}.npz", longest, rods, quantities
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Record a case of the paper.")
    parser.add_argument("repository", type=Path, help="clone of SnakeLearning")
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--court-I-policy", type=Path, help="needed for the courts")
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    policy = arguments.court_I_policy
    if arguments.case in COURTS and policy is None:
        parser.error("the courts need --court-I-policy")
    record(
        arguments.repository.resolve(),
        arguments.case,
        arguments.workers,
        policy and policy.resolve(),
    )
