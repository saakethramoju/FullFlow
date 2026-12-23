"""Thorough builds are being made on their thread when the process forks, or exits.

    python background_check.py fork|exit <folder of kept code>

Prints "ok" and the number of builds asked for when nothing hung and nothing stopped.
"""

import os
import sys
import time


def model():
    import models
    from fullflow import Transient
    from fullflow.Engine import runtime

    runtime.EAGER = True
    network, x, v = models.oscillator(frequency=2.0)
    solver = Transient(network)
    solver.solve(dt=0.01, t_final=0.2, history="tracked", verbose=False)
    return solver._cache()._compiled_transient[1]


if __name__ == "__main__":
    from fullflow.Engine.compiler import background, cache, jit

    mode, cache.FOLDER = sys.argv[1], sys.argv[2]
    compiled = model()
    first = [function for function in compiled.functions if not function.library.thorough]
    assert len(first) >= 3
    for function in first:
        assert background.ask(function)
    # LLVM is at work on the first of them by now, or about to be.
    time.sleep(0.02)
    if mode == "exit":
        print("ok", len(first))
        sys.exit(0)
    child = os.fork()
    if child == 0:
        # A build of the child's own needs what LLVM held when the parent forked.
        try:
            made = jit.Library(first[-1].library.text)
            os._exit(0 if made.thorough else 3)
        except BaseException:
            os._exit(4)
    until = time.monotonic() + 60.0
    while time.monotonic() < until:
        done, status = os.waitpid(child, os.WNOHANG)
        if done:
            break
        time.sleep(0.02)
    else:
        os.kill(child, 9)
        print("the child hung")
        sys.exit(1)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, status
    assert background.wait()
    for function in first:
        assert background.taken(function).thorough
    print("ok", len(first))
