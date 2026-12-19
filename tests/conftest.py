import os

import pytest

os.environ.setdefault("MPLBACKEND", "Agg")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: runs a whole example or a long model")


@pytest.fixture(scope="session", autouse=True)
def code_folder(tmp_path_factory):
    """Compiled code of the tests goes to a folder of their own, not to the user's."""
    try:
        from fullflow.Engine.compiler import cache
    except ImportError:
        yield None
        return
    before = cache.FOLDER
    cache.FOLDER = tmp_path_factory.mktemp("code")
    yield cache.FOLDER
    cache.FOLDER = before


@pytest.fixture(autouse=True)
def eager():
    """Tests make code at a network's first solve, however short, unless they say otherwise."""
    from fullflow.Engine import runtime

    before = runtime.EAGER
    runtime.EAGER = True
    yield
    runtime.EAGER = before
