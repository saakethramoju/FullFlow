"""Compiled code kept between runs: loaded when it fits, made again when it does not."""

import numpy as np
import pytest

pytest.importorskip("llvmlite")

from fullflow import Network, State, Transient
from fullflow.Engine.compiler import cache
from fullflow.System.Component import Component


class Decay(Component):
    def __init__(self, name, network, level, rate):
        super().__init__(name, network)
        self.level = level
        self.rate = rate
        self.flow = State(0.0)

    def evaluate_states(self):
        self.flow.value = -self.rate * self.level.value

    @property
    def dynamics(self):
        return [(self.level, self.flow)]


def solve(rate=0.7):
    network = Network("Decay")
    level = State(2.0)
    Decay("Decay", network, level, rate)
    network.track("level", level)
    result = Transient(network).solve(dt=0.01, t_final=1.0, history="tracked", verbose=False)
    return np.array(result["tracked"]["level"]["values"], dtype=float), Transient


@pytest.fixture
def folder(tmp_path):
    before = (cache.FOLDER, cache.loaded, cache.saved)
    cache.FOLDER = tmp_path
    yield tmp_path
    cache.FOLDER = before[0]


def files(folder):
    return sorted(path for path in folder.rglob("*") if path.is_file())


def test_second_build_loads_what_the_first_saved(folder):
    saved, loaded = cache.saved, cache.loaded
    first, _ = solve()
    # Nothing is loaded but the step loop, whose functions are one program: made once, and taken up again.
    assert cache.saved > saved and cache.loaded - loaded <= 2
    kept = files(folder)
    assert kept
    saved, loaded = cache.saved, cache.loaded
    second, _ = solve()
    assert cache.saved == saved and cache.loaded > loaded
    assert files(folder) == kept
    assert np.array_equal(first, second)


def test_other_numbers_in_the_model_make_other_code(folder):
    first, _ = solve(0.7)
    saved = cache.saved
    other, _ = solve(0.9)
    # The rate is a plain number on the component, so it is part of the code.
    assert cache.saved > saved
    assert not np.array_equal(first, other)
    assert np.allclose(other[-1], 2.0 / (1.0 + 0.9 * 0.01) ** 100, rtol=1e-9)


def test_other_numbers_in_states_are_the_same_code(folder):
    """A script whose input States get other numbers is run again without compiling anything."""
    import models

    def run(rate):
        network, x = models.decay(x0=2.0, rate=rate)
        result = Transient(network).solve(dt=0.01, t_final=1.0, history="tracked", verbose=False)
        return float(result["tracked"]["x"]["values"][-1])

    first = run(3.0)
    saved, loaded = cache.saved, cache.loaded
    other = run(2.5)
    assert cache.saved == saved and cache.loaded > loaded
    assert first == pytest.approx(2.0 / (1.0 + 3.0 * 0.01) ** 100, rel=1e-9)
    assert other == pytest.approx(2.0 / (1.0 + 2.5 * 0.01) ** 100, rel=1e-9)


def test_damaged_files_are_made_again(folder):
    first, _ = solve()
    for index, path in enumerate(files(folder)):
        data = path.read_bytes()
        if index % 3 == 0:
            path.write_bytes(data[:len(data) // 2])
        elif index % 3 == 1:
            path.write_bytes(data[:-1] + bytes([data[-1] ^ 0xFF]))
        else:
            path.write_bytes(b"")
    again, _ = solve()
    assert np.array_equal(first, again)
    third, _ = solve()
    assert np.array_equal(first, third)


def test_code_is_kept_in_one_folder_where_python_was_started(tmp_path, monkeypatch):
    import shutil

    monkeypatch.setattr(cache, "FOLDER", None)
    monkeypatch.setattr(cache, "_started", None)
    monkeypatch.chdir(tmp_path)
    first, _ = solve()
    kept = tmp_path / "fullflow_cache"
    assert kept.is_dir() and cache.folder() == kept
    # The folder says what it is, and keeps itself out of version control and backups.
    assert "safe to delete" in (kept / "README.txt").read_text()
    assert (kept / ".gitignore").read_text() == "*\n"
    assert (kept / "CACHEDIR.TAG").read_text().startswith("Signature: 8a477f597d28d172789f06886806bc55")
    assert any(path.is_dir() for path in kept.iterdir())
    # A script that moves to another directory keeps the one folder.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    second, _ = solve()
    assert cache.folder() == kept and not (elsewhere / "fullflow_cache").exists()
    assert np.array_equal(first, second)
    # Deleting it only means compiling again.
    shutil.rmtree(kept)
    third, _ = solve()
    assert kept.is_dir() and np.array_equal(first, third)


def test_a_folder_that_cannot_be_used_changes_nothing(folder):
    blocked = folder / "file"
    blocked.write_text("not a folder")
    cache.FOLDER = blocked
    saved, loaded = cache.saved, cache.loaded
    first, _ = solve()
    assert (cache.saved, cache.loaded) == (saved, loaded)
    cache.FOLDER = False
    second, _ = solve()
    assert np.array_equal(first, second)


def test_old_files_go_when_the_folder_is_full(folder, monkeypatch):
    solve()
    assert files(folder)
    monkeypatch.setattr(cache, "LIMIT", 1)
    monkeypatch.setattr(cache, "_pruned", False)
    cache.save("ab" + "0" * 62, b"new code")
    assert len([path for path in files(folder) if path.parent.name != "notes"]) <= 1


def test_notes_count_with_the_code_and_one_that_is_read_is_used(folder, monkeypatch):
    import os
    import time

    used, unused = "a" * 64, "b" * 64 + "-order"
    cache.keep_note(used, {"seconds": 1.0})
    cache.keep_note(unused, {"reads": list(range(60))})
    long_ago = time.time() - 1000.0
    for key in (used, unused):
        os.utime(folder / "notes" / key, (long_ago, long_ago))
    assert cache.note(used) == {"seconds": 1.0}
    # The notes alone bring the folder over this limit; the one not read since goes first.
    monkeypatch.setattr(cache, "LIMIT", 200)
    monkeypatch.setattr(cache, "_pruned", False)
    assert cache.save("cd" + "0" * 62, b"code")
    assert cache.note(unused) is None and cache.note(used) == {"seconds": 1.0}
    assert cache.load("cd" + "0" * 62) == b"code"


def test_only_what_fullflow_put_in_the_folder_is_removed(folder, monkeypatch, tmp_path_factory):
    """A folder of kept code may be a directory that holds other things."""
    import os
    import time

    solve()
    code = [path for path in files(folder) if path.parent.name != "notes"]
    assert code
    others = [folder / "results" / "run.txt", folder / "notes" / "todo.txt", folder / "ab" / "table.csv",
              folder / "ab" / ("0" * 64 + ".bak"), folder / "claims" / "mine.txt", folder / "top.txt"]
    for path in others:
        path.parent.mkdir(exist_ok=True)
        path.write_text("x" * 500)
    elsewhere = tmp_path_factory.mktemp("elsewhere")
    (elsewhere / ("c" * 64)).write_text("y" * 500)
    try:
        os.symlink(elsewhere, folder / "cc", target_is_directory=True)
    except (OSError, NotImplementedError):
        pass
    long_ago = time.time() - 30 * 24 * 3600.0
    for path in others + [elsewhere / ("c" * 64)]:
        os.utime(path, (long_ago, long_ago))
    monkeypatch.setattr(cache, "LIMIT", 100)
    monkeypatch.setattr(cache, "_pruned", False)
    assert cache.save("ab" + "0" * 62, b"new code")
    assert all(path.read_text() == "x" * 500 for path in others)
    assert (elsewhere / ("c" * 64)).read_text() == "y" * 500
    assert not any(path.exists() for path in code)
    assert cache.load("ab" + "0" * 62) == b"new code"


def test_what_a_process_that_ended_left_half_done_goes_after_an_hour(folder, monkeypatch):
    import os
    import time

    assert cache.save("ab" + "1" * 62, b"code")
    left = [folder / "ab" / ".new-abcd1234", folder / "notes" / ".new-efgh_678", folder / "claims" / ("e" * 64)]
    # One that is being written now, and files of someone else's that only begin like FullFlow's.
    fresh = [folder / "ab" / ".new-ijkl9012", folder / "claims" / ("f" * 64), folder / "ab" / ".new-upload",
             folder / "claims" / "mine"]
    for path in left + fresh:
        path.parent.mkdir(exist_ok=True)
        path.write_text("half")
    long_ago = time.time() - 2 * cache._LEFT
    for path in left + fresh[2:]:
        os.utime(path, (long_ago, long_ago))
    monkeypatch.setattr(cache, "_pruned", False)
    assert cache.save("ab" + "2" * 62, b"code")
    assert not any(path.exists() for path in left) and all(path.exists() for path in fresh)


def test_a_file_under_a_name_like_fullflows_that_fullflow_did_not_write_stays(folder, monkeypatch):
    import os
    import time

    assert cache.save("ab" + "1" * 62, bytes(600))
    cache.keep_note("c" * 64, {"seconds": 1.0})
    others = [folder / "ab" / ("d" * 64), folder / "notes" / ("e" * 64 + "-order")]
    for path in others:
        path.write_text("someone else's " * 40)
    long_ago = time.time() - 30 * 24 * 3600.0
    for path in others + [folder / "ab" / ("ab" + "1" * 62), folder / "notes" / ("c" * 64)]:
        os.utime(path, (long_ago, long_ago))
    monkeypatch.setattr(cache, "LIMIT", 200)
    monkeypatch.setattr(cache, "_pruned", False)
    assert cache.save("ab" + "2" * 62, b"new code")
    assert all(path.read_text() == "someone else's " * 40 for path in others)
    assert cache.load("ab" + "1" * 62) is None and cache.note("c" * 64) is None
    assert cache.load("ab" + "2" * 62) == b"new code"


def test_a_folder_that_is_a_link_is_held_at_its_limit(folder, monkeypatch, tmp_path_factory):
    import os

    real = tmp_path_factory.mktemp("real")
    link = folder / "linked"
    try:
        os.symlink(real, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("no links here")
    monkeypatch.setattr(cache, "FOLDER", link)
    monkeypatch.setattr(cache, "LIMIT", 3000)
    monkeypatch.setattr(cache, "_pruned", False)
    for index in range(12):
        key = "ab" + f"{index:x}" * 62
        assert cache.save(key, bytes(1000)) and cache.load(key) == bytes(1000)
    kept = [path for path in (real / "ab").iterdir()]
    assert 1 <= len(kept) <= 3


def test_the_file_just_saved_stays_and_a_limit_of_nothing_keeps_nothing(folder, monkeypatch):
    monkeypatch.setattr(cache, "LIMIT", 1500)
    monkeypatch.setattr(cache, "_pruned", False)
    for index in range(6):
        key = "ab" + f"{index}" * 62
        assert cache.save(key, bytes(1000)) and cache.load(key) == bytes(1000)
        assert len([path for path in files(folder) if path.parent.name == "ab"]) == 1
    # More than the folder may hold is not kept at all.
    assert not cache.save("ab" + "9" * 62, bytes(2000)) and cache.load("ab" + "9" * 62) is None
    monkeypatch.setattr(cache, "LIMIT", 0)
    before = sorted(files(folder))
    assert cache.folder() is None and not cache.save("ab" + "8" * 62, b"code")
    monkeypatch.setattr(cache, "LIMIT", 1500)
    assert sorted(files(folder)) == before


def test_kept_code_is_loaded_with_its_text_where_the_engine_needs_it(folder, monkeypatch):
    """Kept machine code is loaded without parsing its program text. Where an engine finds nothing that way, it is parsed."""
    import llvmlite.binding as llvm

    from fullflow.Engine.compiler import jit

    first = solve()
    real = llvm.ExecutionEngine.get_function_address
    asked = []

    def nothing_once(self, name):
        asked.append(name)
        return 0 if len(asked) == 1 else real(self, name)

    monkeypatch.setattr(jit, "_bare", True)
    monkeypatch.setattr(llvm.ExecutionEngine, "get_function_address", nothing_once)
    loaded = cache.loaded
    again = solve()
    assert cache.loaded > loaded and asked
    assert np.array_equal(first[0], again[0])
    # From then on the text is parsed at once.
    assert jit._bare is False


def test_a_process_that_goes_on_saving_stays_near_the_limit(folder, monkeypatch):
    """The folder is looked at again whenever a process has saved an eighth of the limit."""
    limit = 64 * 1024
    monkeypatch.setattr(cache, "LIMIT", limit)
    monkeypatch.setattr(cache, "_pruned", False)
    monkeypatch.setattr(cache, "_since", 0)
    most = 0
    for index in range(300):
        assert cache.save(f"{index:064x}"[::-1], bytes(1024))
        most = max(most, sum(path.stat().st_size for path in files(folder)))
    assert limit // 2 <= most <= limit + limit // 4


def test_a_program_named_while_another_is_being_named_keeps_its_own_name(monkeypatch):
    """Programs are named on the thread of the script and on the thread that makes the faster code."""
    import hashlib

    first, second = "one program " * 40, "another program " * 40
    monkeypatch.setattr(cache, "_named", (None, {}))
    names = cache.name(first, "machine"), cache.name(second, "machine")
    assert names[0] != names[1]
    monkeypatch.setattr(cache, "_named", (None, {}))
    real = hashlib.sha256
    meanwhile = []

    class Digest:
        def __init__(self, *given):
            self.digest = real(*given)

        def update(self, data):
            self.digest.update(data)
            if data == first.encode() and not meanwhile:
                # The other thread names its program while this one's text is being digested.
                meanwhile.append(cache.name(second, "machine"))

        def hexdigest(self):
            return self.digest.hexdigest()

    monkeypatch.setattr(cache.hashlib, "sha256", Digest)
    assert cache.name(first, "machine") == names[0]
    assert meanwhile == [names[1]]
    assert cache.name(second, "machine") == names[1] and cache.name(first, "machine") == names[0]


def test_a_model_is_the_same_code_at_every_run_of_its_script():
    """Sets of names and of States come in another order in each process; the code must not follow them."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).with_name("same_text_check.py")
    found = []
    for seed in ("1", "2", "3"):
        done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                              env=dict(os.environ, PYTHONHASHSEED=seed), cwd=str(script.parent))
        assert done.returncode == 0, done.stderr[-2000:]
        found.append(done.stdout.strip().splitlines()[-1])
    assert found[0].startswith("programs ") and int(found[0].split()[1]) >= 2
    assert found[0] == found[1] == found[2]


def test_a_file_under_another_file_s_name_is_made_again(folder):
    """Two files that changed places, each whole: neither is taken for the code its name stands for."""
    first, _ = solve()
    code = [path for path in files(folder) if len(path.name) == 64]
    assert len(code) >= 2
    contents = [path.read_bytes() for path in code]
    # Every file gets the bytes of the next one, as a sync or a restore can leave them.
    for path, other in zip(code, contents[1:] + contents[:1]):
        path.write_bytes(other)
    saved, loaded = cache.saved, cache.loaded
    again, _ = solve()
    assert np.array_equal(first, again)
    assert cache.loaded - loaded <= 2 and cache.saved > saved
    third, _ = solve()
    assert np.array_equal(first, third)
    assert cache.loaded > loaded


def test_the_name_a_file_is_kept_under_is_part_of_what_it_holds(folder):
    cache.save("a" * 64, b"some code")
    cache.save("b" * 64, b"other code")
    assert cache.load("a" * 64) == b"some code" and cache.load("b" * 64) == b"other code"
    (folder / "aa" / ("a" * 64)).write_bytes((folder / "bb" / ("b" * 64)).read_bytes())
    assert cache.load("a" * 64) is None
    # The file that was not what its name said is gone, and the other one is as it was.
    assert not (folder / "aa" / ("a" * 64)).exists()
    assert cache.load("b" * 64) == b"other code"


@pytest.mark.parametrize("value, found", [(1.5, 1.5), (3, 3.0), (0, 0.0), (-1.0, None), (float("nan"), None),
                                          (float("inf"), None), (True, None), ("3", None), (None, None),
                                          ([1.0], None), ({"a": 1}, None)])
def test_a_number_of_a_note_is_a_number_or_nothing(value, found):
    assert cache.number({"time": value}, "time") == found
    assert cache.number({}, "time") is None
