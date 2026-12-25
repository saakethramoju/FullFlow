"""A transient solve starts in Python, and code is made for its network once that pays."""

import copy

import numpy as np
import pytest

pytest.importorskip("llvmlite")

from fullflow import Transient
from fullflow.Engine import runtime, worth

import models

# FullFlow decides by the times it measures, and those differ from one machine to the next
# and from one run to the next. The tests give it these times in their place, so that it
# decides the same way wherever they run.
STEP = 1e-3         # seconds one step takes in Python
START = 2e-3        # seconds a solve takes before its first step, and an initialize() in all
EVALUATION = 1e-5   # seconds one evaluation of the network takes in Python
COMPILED = 5e-2     # seconds a whole solve takes on compiled code
BUILD = 0.22        # seconds a build is expected to take,
BUILD_AN_ITEM = 6e-4    # and more for each State and attribute the components read or write


@pytest.fixture(autouse=True)
def the_same_times_on_every_machine(monkeypatch):
    """Whatever the clock said, a step, a start, an evaluation and a compiled solve took the times above, and a build is expected to."""
    measured = {name: getattr(worth.Worth, name) for name in ("stepped", "spent", "ended", "ahead")}

    def stepped(self, seconds, left):
        measured["stepped"](self, STEP, left)

    def spent(self, seconds):
        measured["spent"](self, START)

    def ended(self, cache, seconds, compiled):
        measured["ended"](self, cache, COMPILED if compiled else self.python_seconds - self.before, compiled)

    def ahead(self, cache, left):
        timed = cache.__dict__.get("_evaluation_seconds")
        if timed is not None:
            cache._evaluation_seconds = (timed[0], EVALUATION)
        measured["ahead"](self, cache, left)

    for name, function in (("stepped", stepped), ("spent", spent), ("ended", ended), ("ahead", ahead)):
        monkeypatch.setattr(worth.Worth, name, function)
    monkeypatch.setattr(worth, "_BUILD_SECONDS", BUILD)
    monkeypatch.setattr(worth, "_BUILD_SECONDS_AN_ITEM", BUILD_AN_ITEM)


@pytest.fixture(autouse=True)
def as_fullflow_runs_by_itself(tmp_path):
    """Here FullFlow decides when code is made, as it does for a user, in a folder nothing ran in before."""
    from fullflow.Engine.compiler import cache

    before, folder = runtime.EAGER, cache.FOLDER
    runtime.EAGER = False
    cache.FOLDER = tmp_path
    yield
    runtime.EAGER = before
    cache.FOLDER = folder


def tracks(result):
    return {name: np.array(entry["values"], dtype=float) for name, entry in result["tracked"].items()}


def code(solver):
    entry = solver._cache().__dict__.get("_compiled_transient")
    return entry[1] if entry is not None else None


def close(first, second, tolerance=1e-9):
    assert first.keys() == second.keys()
    for name in first:
        peak = float(np.max(np.abs(first[name])))
        assert np.max(np.abs(first[name] - second[name])) <= tolerance * peak, name


def eager_answer(build, **solve):
    """What a solve gives when code is made before its first step."""
    runtime.EAGER = True
    try:
        network = build()[0]
        solver = Transient(network)
        found = tracks(solver.solve(history="tracked", verbose=False, **solve))
        assert code(solver) is not None
        return found
    finally:
        runtime.EAGER = False


def test_a_short_first_solve_runs_in_python_and_makes_no_code():
    network = models.coupled_tanks()[0]
    solver = Transient(network)
    found = tracks(solver.solve(dt=0.1, t_final=2.0, history="tracked", verbose=False))
    record = worth.worth_of(network)
    assert code(solver) is None and not record.open
    # Python took all twenty steps, which is far less than a build takes.
    assert record.python_seconds == pytest.approx(START + 20 * STEP)
    assert record.python_seconds < record.cost
    close(found, eager_answer(models.coupled_tanks, dt=0.1, t_final=2.0))


def test_a_solve_with_many_steps_to_come_makes_code_after_its_first_steps(monkeypatch):
    # Four hundred steps are to come. A build that is taken to cost as much as fifty of them
    # pays, which shows once the first two are timed: the evaluations alone did not show it.
    monkeypatch.setattr(worth, "_BUILD_SECONDS", 50 * STEP)
    monkeypatch.setattr(worth, "_BUILD_SECONDS_AN_ITEM", 0.0)
    network = models.oscillator()[0]
    solver = Transient(network)
    found = tracks(solver.solve(dt=0.01, t_final=4.0, history="tracked", verbose=False))
    record = worth.worth_of(network)
    assert record.open and code(solver) is not None
    # Python took two steps one at a time; the compiled loop took the rest.
    assert record.python_seconds == pytest.approx(START + 2 * STEP)
    assert len(found["x"]) == 401
    close(found, eager_answer(models.oscillator, dt=0.01, t_final=4.0))


def test_short_solves_add_up_to_a_build(monkeypatch):
    network = models.decay()[0]
    solver = Transient(network)
    start = network.snapshot()
    first = tracks(solver.solve(dt=0.01, t_final=1.0, history="tracked", verbose=False))
    record = worth.worth_of(network)
    assert not record.open and code(solver) is None
    # A build is taken to cost what two and a half of these solves took in Python.
    monkeypatch.setattr(worth, "_BUILD_SECONDS", 2.5 * record.python_seconds)
    monkeypatch.setattr(worth, "_BUILD_SECONDS_AN_ITEM", 0.0)
    answers = []
    made_at = None
    for number in range(2, 7):
        network.restore(start)
        answers.append(tracks(solver.solve(dt=0.01, t_final=1.0, history="tracked", verbose=False)))
        if made_at is None and code(solver) is not None:
            made_at = number
    # Two solves in Python are less than a build and three are more: the fourth starts on code.
    assert made_at == 4
    for found in answers:
        close(first, found)
    # Once there is code, every solve runs on it from its start: the last two are the same to the last bit.
    assert all(np.array_equal(answers[-1][name], answers[-2][name]) for name in first)


def test_initialize_alone_makes_no_code_and_runs_on_it_once_it_is_there(monkeypatch):
    network = models.coupled_tanks()[0]
    solver = Transient(network)
    start = network.snapshot()
    solver.initialize()
    assert code(solver) is None
    monkeypatch.setattr(worth, "_BUILD_SECONDS", 1e-6)
    monkeypatch.setattr(worth, "_BUILD_SECONDS_AN_ITEM", 0.0)
    solver.solve(dt=0.1, t_final=2.0, history="tracked", verbose=False)
    assert worth.worth_of(network).open and code(solver) is not None
    network.restore(start)
    solver.initialize()
    assert code(solver) is not None


def test_a_copy_of_a_network_starts_as_a_new_one(monkeypatch):
    monkeypatch.setattr(worth, "_BUILD_SECONDS", 1e-6)
    monkeypatch.setattr(worth, "_BUILD_SECONDS_AN_ITEM", 0.0)
    network = models.decay()[0]
    start = network.snapshot()
    solver = Transient(network)
    first = tracks(solver.solve(dt=0.01, t_final=1.0, history="tracked", verbose=False))
    record = worth.worth_of(network)
    assert record.open and code(solver) is not None
    # The code holds memory of this process and cannot be copied: the copy is made without it.
    network.restore(start)
    twin = copy.deepcopy(network)
    assert worth.worth_of(twin) is not record and not worth.worth_of(twin).open
    again = Transient(twin)
    close(first, tracks(again.solve(dt=0.01, t_final=1.0, history="tracked", verbose=False)))
    assert code(again) is not None
    # The network that was copied still has its code.
    assert code(solver) is not None


def test_eager_makes_code_before_the_first_step():
    runtime.EAGER = True
    network = models.decay()[0]
    solver = Transient(network)
    solver.solve(dt=0.01, t_final=0.1, history="tracked", verbose=False)
    assert code(solver) is not None


def run_of_a_script(build, **solve):
    """What one run of a script does: build the model, solve it once. Returns (tracks, whether it has code, its record)."""
    network = build()[0]
    solver = Transient(network)
    found = tracks(solver.solve(history="tracked", verbose=False, **solve))
    return found, code(solver) is not None, worth.worth_of(network)


def runs_until_both_ways_are_timed(monkeypatch):
    """Runs of one script, each a new model in a new solver, as far as the first run on code loaded from disk."""
    solve = dict(dt=0.01, t_final=4.0)
    # However long a build is taken to take, a solve of this model counts between runs.
    monkeypatch.setattr(worth, "_KEEP", 0.0)
    first, has_code, record = run_of_a_script(models.oscillator, **solve)
    assert not has_code and record.note["python"] > 0.0
    # A build is taken to cost what one and a half of these solves took: the second run's time adds up to it.
    monkeypatch.setattr(worth, "_BUILD_SECONDS", 1.5 * record.note["python"])
    monkeypatch.setattr(worth, "_BUILD_SECONDS_AN_ITEM", 0.0)
    second, has_code, record = run_of_a_script(models.oscillator, **solve)
    assert not has_code and record.note["spent"] >= record.cost
    # The third run starts on compiled code, which it has to make.
    third, has_code, record = run_of_a_script(models.oscillator, **solve)
    assert has_code and record.started == "compiled" and "compiled" not in record.note
    # The fourth loads it, and its time is what a later run on compiled code takes.
    fourth, has_code, record = run_of_a_script(models.oscillator, **solve)
    assert has_code and record.started == "compiled" and record.note["compiled"] > 0.0
    for found in (second, third, fourth):
        close(first, found)
    return first, solve


def test_runs_of_a_script_add_up_to_a_build_and_keep_the_faster_way(monkeypatch):
    first, solve = runs_until_both_ways_are_timed(monkeypatch)
    # Compiled runs that are the faster ones are what later runs make.
    monkeypatch.setattr(worth, "_FASTER", float("inf"))
    found, has_code, record = run_of_a_script(models.oscillator, **solve)
    assert has_code and record.started == "compiled"
    close(first, found)


def test_runs_of_a_script_go_back_to_python_where_compiled_code_was_no_faster(monkeypatch):
    first, solve = runs_until_both_ways_are_timed(monkeypatch)
    monkeypatch.setattr(worth, "_FASTER", 0.0)
    # Nor do the first steps of such a run make code, although a build is now taken to cost nothing:
    # the solve looks no longer than the one that was timed.
    monkeypatch.setattr(worth, "_BUILD_SECONDS", 1e-6)
    found, has_code, record = run_of_a_script(models.oscillator, **solve)
    assert not has_code and record.started == "python" and record.declined > 0.0
    close(first, found)


def test_a_run_that_made_its_code_once_more_does_not_say_how_long_later_runs_take(monkeypatch):
    """After a new FullFlow, or with an emptied folder of code, one run makes again what the runs before loaded."""
    from fullflow.Engine.compiler import cache as kept

    first, solve = runs_until_both_ways_are_timed(monkeypatch)
    real = worth.Worth.ended

    def made_again(self, cache, seconds, compiled):
        # As if this run had saved code: it made what it could not load.
        kept.saved += 1
        real(self, cache, seconds, compiled)

    def timed_before(record, seconds):
        """Write into the note that a run on loaded code took ``seconds``, which no run here takes."""
        kept.keep_note(record.mark, dict(record.note, compiled=seconds))

    found, has_code, record = run_of_a_script(models.oscillator, **solve)
    timed_before(record, 0.0123)
    monkeypatch.setattr(worth.Worth, "ended", made_again)
    found, has_code, record = run_of_a_script(models.oscillator, **solve)
    assert has_code and record.started == "compiled"
    # Its time is not taken for the time of a run on compiled code.
    assert record.note["again"] == 1.0 and record.note["compiled"] == 0.0123
    monkeypatch.setattr(worth.Worth, "ended", real)
    found, has_code, record = run_of_a_script(models.oscillator, **solve)
    # The next run loads the code: its time is, and the run before is forgotten.
    assert has_code and record.started == "compiled" and "again" not in record.note
    assert record.note["compiled"] == COMPILED
    close(first, found)
    # A script whose every run makes its code again is timed by such runs, from the second of them on.
    timed_before(record, 0.0123)
    monkeypatch.setattr(worth.Worth, "ended", made_again)
    found, has_code, record = run_of_a_script(models.oscillator, **solve)
    assert record.note["again"] == 1.0 and record.note["compiled"] == 0.0123
    found, has_code, record = run_of_a_script(models.oscillator, **solve)
    assert record.note["again"] == 2.0 and record.note["compiled"] == COMPILED


def test_a_script_that_builds_sent_to_python_tries_its_code_again_now_and_then(monkeypatch):
    """A model that is edited between runs makes its code at each of them. Its time with a build
    in it may send the script to Python; once the edits stop, the code in the folder is far faster."""
    from fullflow.Engine.compiler import cache as kept

    first, solve = runs_until_both_ways_are_timed(monkeypatch)
    real = worth.Worth.ended

    def made_again(self, cache, seconds, compiled):
        kept.saved += 1
        real(self, cache, seconds, compiled)

    # Two runs in a row that make their code: the second one's time is taken for compiled code,
    monkeypatch.setattr(worth.Worth, "ended", made_again)
    for _ in range(2):
        found, has_code, record = run_of_a_script(models.oscillator, **solve)
        assert has_code and record.started == "compiled"
    assert record.note["again"] == 2.0
    monkeypatch.setattr(worth.Worth, "ended", real)
    # and it is no faster than Python.
    kept.keep_note(record.mark, dict(record.note, compiled=10.0 * record.note["python"]))
    routes = []
    for _ in range(3):
        found, has_code, record = run_of_a_script(models.oscillator, **solve)
        routes.append(record.started)
        close(first, found)
    # The first run after is sent to Python, the second tries the code that lies in the folder,
    # and its time, with no build in it, is what the runs from then on go by.
    assert routes == ["python", "compiled", "compiled"]
    assert record.note["compiled"] == COMPILED and "again" not in record.note and "sent" not in record.note
    # While every run still makes its code, the tries thin out: the second, the fourth, the eighth,
    # each with the run after it, which would find what the try kept had the model been left alone.
    kept.keep_note(record.mark, dict(record.note, compiled=10.0 * record.note["python"], again=2.0))
    monkeypatch.setattr(worth.Worth, "ended", made_again)
    routes = []
    for _ in range(12):
        found, has_code, record = run_of_a_script(models.oscillator, **solve)
        routes.append(record.started)
        if record.started == "compiled":
            # Its time has a build in it again.
            kept.keep_note(record.mark, dict(record.note, compiled=10.0 * record.note["python"]))
    assert routes == ["python", "compiled", "compiled", "compiled", "compiled", "python", "python", "compiled",
                      "compiled", "python", "python", "python"]
    # The edits stop: the next try makes the code once more, and the run after it is on kept code for good.
    monkeypatch.setattr(worth.Worth, "ended", real)
    routes = []
    for index in range(8):
        if index == 4:
            monkeypatch.setattr(worth.Worth, "ended", real)
        found, has_code, record = run_of_a_script(models.oscillator, **solve)
        routes.append(record.started)
    assert routes[3:] == ["compiled"] * 5 and record.note["compiled"] == COMPILED and "sent" not in record.note


@pytest.mark.parametrize("sent", [2.5, 1e30, -3.0, "many", float("nan")])
def test_a_count_of_runs_that_is_none_is_counted_anew(monkeypatch, sent):
    from fullflow.Engine.compiler import cache as kept

    first, solve = runs_until_both_ways_are_timed(monkeypatch)
    found, has_code, record = run_of_a_script(models.oscillator, **solve)
    kept.keep_note(record.mark, dict(record.note, compiled=10.0 * record.note["python"], again=2.0, sent=sent))
    routes = [run_of_a_script(models.oscillator, **solve)[2].started for _ in range(2)]
    assert routes == ["python", "compiled"]


def test_a_solve_much_longer_than_the_one_that_was_timed_gets_code_again(monkeypatch):
    first, solve = runs_until_both_ways_are_timed(monkeypatch)
    monkeypatch.setattr(worth, "_FASTER", 0.0)
    # The script is edited to run twenty times as far: what the short solve showed no longer holds.
    longer = dict(dt=0.01, t_final=80.0)
    found, has_code, record = run_of_a_script(models.oscillator, **longer)
    assert has_code and record.started == "python" and "python" not in record.note
    # The next run of the edited script starts on compiled code.
    found, has_code, record = run_of_a_script(models.oscillator, **longer)
    assert has_code and record.started == "compiled"


def test_a_solve_too_short_to_matter_is_not_added_up_between_runs():
    for _ in range(3):
        found, has_code, record = run_of_a_script(models.decay, dt=0.1, t_final=1.0)
        assert not has_code
        assert "spent" not in record.note and record.note["python"] < worth._KEEP * record.cost


def test_a_solve_that_forecasts_said_was_short_gets_code_once_it_has_run_long(monkeypatch):
    # The forecast is made to say that nothing is left; ten builds' time in Python is then the limit.
    monkeypatch.setattr(worth.Worth, "forecast", lambda self: 0.0)
    monkeypatch.setattr(worth, "_AHEAD", float("inf"))
    monkeypatch.setattr(worth, "_BUILD_SECONDS", 2e-3)
    monkeypatch.setattr(worth, "_BUILD_SECONDS_AN_ITEM", 0.0)
    network = models.oscillator()[0]
    solver = Transient(network)
    found = tracks(solver.solve(dt=0.01, t_final=4.0, history="tracked", verbose=False))
    record = worth.worth_of(network)
    assert record.open and code(solver) is not None
    # Python took steps for ten builds' time, not for the whole solve.
    assert 10 * record.cost <= record.python_seconds <= 10 * record.cost + 2 * STEP
    close(found, eager_answer(models.oscillator, dt=0.01, t_final=4.0))


@pytest.mark.parametrize("words", [
    '{"python": "fast", "compiled": "slow"}', '{"spent": {"a": 1}}', '{"spent": null}', '{"python": [1, 2]}',
    '{"python": NaN, "compiled": Infinity}', '{"python": -1.0, "compiled": true, "spent": "3"}',
    '{"reads": [1, 2], "writes": 7}', '{"reads": {"0": [["a", "x", 3]]}}', '{"made": "yes"}', '[1, 2]', '"words"',
    '{"python": 1e400}', '{"reads": [[0, "level"], [99, "x"], 5]}', "{", "",
])
def test_a_note_of_another_make_only_means_that_the_runs_are_timed_again(monkeypatch, words):
    """Whatever lies in the folder under a note's name: no solve stops over it, and no result changes."""
    from fullflow.Engine.compiler import cache

    solve = dict(dt=0.01, t_final=4.0)
    monkeypatch.setattr(worth, "_KEEP", 0.0)
    first, has_code, record = run_of_a_script(models.oscillator, **solve)
    notes = sorted((cache.folder() / "notes").iterdir())
    assert notes
    # Every name a note is kept under, the ones this model has and the ones it would have.
    names = {path.name for path in notes} | {record.mark, record.mark + "-order", record.mark + "-reads"}
    for run in range(3):
        for name in names:
            (cache.folder() / "notes" / name).write_text(words)
        found, has_code, record = run_of_a_script(models.oscillator, **solve)
        close(first, found)
        # What the run kept of the note are times that are numbers.
        assert all(type(value) is float and 0.0 <= value < float("inf")
                   for name, value in record.note.items() if name != "made")
        assert record.note.get("made", True) is True
    eager = eager_answer(models.oscillator, **solve)
    close(first, eager)
