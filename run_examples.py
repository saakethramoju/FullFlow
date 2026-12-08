"""Run FullFlow examples and record execution times and exit status."""

import argparse
import csv
import fnmatch
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
from datetime import datetime
from time import perf_counter


def run_example(script, log, env, timeout):
    start = perf_counter()
    with log.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(
            [sys.executable, "-u", str(script)],
            cwd=script.parent,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=os.name == "posix",
        )
        try:
            code = process.wait(timeout=timeout or None)
            status = "PASS" if code == 0 else "FAIL"
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            if os.name == "posix":
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                process.kill()
            code = process.wait()
            if isinstance(exc, KeyboardInterrupt):
                raise
            status = "TIMEOUT"
    return status, perf_counter() - start, code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", default="*", help="Example path glob, relative to examples/")
    parser.add_argument("--timeout", type=float, default=0, help="Seconds per example (0 = unlimited)")
    parser.add_argument("--threads", type=int, help="Numerical library threads per process")
    args = parser.parse_args()
    if args.timeout < 0 or (args.threads is not None and args.threads < 1):
        parser.error("Timeout must be nonnegative and threads must be positive.")

    root = next((p for p in Path(__file__).resolve().parents
                 if (p / "examples").is_dir() and (p / "src" / "fullflow").is_dir()), None)
    if root is None:
        parser.error("Place this script inside the FullFlow repository.")

    examples = root / "examples"
    scripts = sorted(p.relative_to(examples) for p in examples.rglob("*.py")
                     if p.name != "__init__.py" and "__pycache__" not in p.parts
                     and fnmatch.fnmatch(p.relative_to(examples).as_posix(), args.match))
    if not scripts:
        parser.error("No matching examples found.")

    logs = Path(__file__).resolve().parent / "example_runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    logs.mkdir(parents=True)
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root / "src"), env.get("PYTHONPATH")]))
    if args.threads is not None:
        for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
            env[key] = str(args.threads)

    print(f"Running {len(scripts)} examples with {sys.executable}", flush=True)
    print(f"Source: {root / 'src'}\nLogs: {logs}", flush=True)
    start = perf_counter()
    counts = {"PASS": 0, "FAIL": 0, "TIMEOUT": 0}

    with tempfile.TemporaryDirectory(prefix="fullflow_examples_") as temp:
        work = Path(temp) / "examples"
        shutil.copytree(examples, work, ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"))
        with (logs / "summary.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["example", "status", "seconds", "return_code", "log"])
            file.flush()
            for index, relative in enumerate(scripts, 1):
                log = (logs / relative).with_suffix(".log")
                log.parent.mkdir(parents=True, exist_ok=True)
                print(f"[{index:02d}/{len(scripts):02d}] {relative.as_posix()}", flush=True)
                status, elapsed, code = run_example(work / relative, log, env, args.timeout)
                counts[status] += 1
                writer.writerow([relative.as_posix(), status, f"{elapsed:.6f}", code, log.relative_to(logs).as_posix()])
                file.flush()
                print(f"    {status:7s} {elapsed:9.3f} s", flush=True)

    summary = (f"Passed: {counts['PASS']}/{len(scripts)} | Failed: {counts['FAIL']} | "
               f"Timed out: {counts['TIMEOUT']} | Total: {perf_counter() - start:.3f} s")
    print(f"\n{summary}\nLogs: {logs}", flush=True)
    (logs / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    return int(counts["FAIL"] + counts["TIMEOUT"] > 0)


if __name__ == "__main__":
    sys.exit(main())
