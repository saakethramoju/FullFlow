"""Every example script runs unchanged, and a repeated solve gives the first answer."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SCRIPTS = sorted(EXAMPLES.glob("*/*.py"))
# Long examples, run only when FULLFLOW_ALL_EXAMPLES is set.
LONG = {"19combustion_nozzle", "6bang_bang_control", "20cavitating_venturi", "8flow_mixer",
        "26engine_startup", "4copv_blowdown", "9flow_splitter", "30monte_carlo"}

REPEAT_CHECK = Path(__file__).with_name("repeat_check.py")


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    folder = tmp_path_factory.mktemp("examples")
    shutil.copytree(EXAMPLES, folder / "examples")
    return folder / "examples"


def run(script, *arguments):
    environment = dict(os.environ, MPLBACKEND="Agg", BROWSER="true")
    return subprocess.run([sys.executable, *arguments, str(script)], cwd=script.parent,
                          capture_output=True, text=True, env=environment, timeout=1800)


@pytest.mark.slow
@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: f"{path.parent.name}/{path.stem}")
def test_example_runs(workspace, script):
    if script.stem in LONG and not os.environ.get("FULLFLOW_ALL_EXAMPLES"):
        pytest.skip("long example")
    done = run(workspace / script.relative_to(EXAMPLES))
    assert done.returncode == 0, done.stderr[-2000:]


REPEATS = ["transient/32stock_market", "transient/6bang_bang_control", "transient/25sudden_valve_opening",
           "transient/18relief_valve", "transient/31cruise_control", "transient/33predator_prey",
           "transient/21gas_turbine", "transient/7pump_transient", "transient/23water_hammer",
           "transient/13heat_exchanger"]
# The first solve of this one corrects its order of evaluation once, at a step the general solver
# takes, so it counts one more step solve than a repeat. A repeat must run to the end.
RUNS_AGAIN = ["transient/26engine_startup"]


@pytest.mark.slow
@pytest.mark.parametrize("name", REPEATS)
def test_repeat_matches_first(workspace, name):
    script = workspace / f"{name}.py"
    done = run(script, str(REPEAT_CHECK))
    assert done.returncode == 0, (done.stdout + done.stderr)[-3000:]


@pytest.mark.slow
@pytest.mark.parametrize("name", ["transient/6bang_bang_control", "transient/25sudden_valve_opening",
                                  "transient/18relief_valve", "transient/10custom_component"])
def test_repeat_is_close_to_a_first_solve_that_python_took_part_of(workspace, name):
    # Left to itself FullFlow starts a network's first solve in Python and makes code when
    # that pays, so a first solve and its repeat may run on different code.
    script = workspace / f"{name}.py"
    done = run(script, str(REPEAT_CHECK), "close")
    assert done.returncode == 0, (done.stdout + done.stderr)[-3000:]


@pytest.mark.slow
@pytest.mark.parametrize("name", RUNS_AGAIN)
def test_repeat_runs_to_the_end(workspace, name):
    script = workspace / f"{name}.py"
    done = run(script, str(REPEAT_CHECK), "runs")
    assert done.returncode == 0, (done.stdout + done.stderr)[-3000:]
