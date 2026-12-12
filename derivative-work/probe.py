"""Bounded local script runner with import provenance and optional profiling."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

ROOT = Path(os.environ['FULLFLOW_ROOT']).resolve()
KIT = Path(__file__).resolve().parent
WORKER = r"""
import cProfile, faulthandler, importlib, json, os, pathlib, pstats, runpy, sys
script, profile, every, expected, *args = sys.argv[1:]
sys.path.insert(0, str(pathlib.Path(script).parent))
import fullflow
actual = pathlib.Path(fullflow.__file__).resolve()
print('FULLFLOW', fullflow.__version__, actual, flush=True)
if not actual.is_relative_to(pathlib.Path(expected).resolve()):
    raise RuntimeError('Imported FullFlow is not the intended checkout')
faulthandler.enable()
if float(every)>0:
    faulthandler.dump_traceback_later(float(every), repeat=True)
sys.argv = [script, *args]
prof = cProfile.Profile() if profile else None
try:
    if prof: prof.enable()
    runpy.run_path(script, run_name='__main__')
finally:
    if prof:
        prof.disable()
        prof.dump_stats(profile)
        with open(profile+'.txt', 'w') as out:
            pstats.Stats(prof, stream=out).strip_dirs().sort_stats('cumulative').print_stats(35)
    faulthandler.cancel_dump_traceback_later()
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cwd', required=True, type=Path)
    p.add_argument('--script', required=True, type=Path)
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--label', required=True)
    p.add_argument('--timeout', type=float, default=90)
    p.add_argument('--stack-interval', type=float, default=20)
    p.add_argument('--profile', action='store_true')
    p.add_argument('--script-arg', action='append', default=[])
    a=p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_.-]+',a.label) or a.label in ('.','..') or a.timeout<=0 or a.stack_interval<0:
        p.error('Invalid label or timing')
    cwd=a.cwd.resolve()
    script=(cwd/a.script).resolve() if not a.script.is_absolute() else a.script.resolve()
    if not cwd.is_dir() or not script.is_file(): p.error('Consumer script/cwd unavailable')
    logs=KIT/'logs'/a.label
    logs.mkdir(parents=True,exist_ok=False)
    python=a.python
    if Path(python).exists(): python=str(Path(python).absolute())
    profile=str(logs/'profile.pstats') if a.profile else ''
    command=[python,'-u','-c',WORKER,str(script),profile,str(a.stack_interval),str(ROOT/'src'),*a.script_arg]
    env={**os.environ,'PYTHONPATH':str(ROOT/'src')+os.pathsep+os.environ.get('PYTHONPATH',''),'MPLBACKEND':'Agg'}
    start=time.perf_counter()
    timed_out=False
    with (logs/'run.log').open('wb') as out:
        proc=subprocess.Popen(command,cwd=cwd,env=env,stdout=out,stderr=subprocess.STDOUT)
        try:
            proc.wait(timeout=a.timeout)
        except subprocess.TimeoutExpired:
            timed_out=True
            try:
                if os.name=='posix': proc.send_signal(signal.SIGINT)
                else: proc.terminate()
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill();proc.wait()
    report={'status':'TIMEOUT' if timed_out else 'PASS' if proc.returncode==0 else 'FAIL','seconds':round(time.perf_counter()-start,3),'returncode':proc.returncode,'timeout_seconds':a.timeout,'profile':a.profile,'script':str(script),'cwd':str(cwd),'python':python,'source':str(ROOT/'src'),'args':a.script_arg}
    try:
        report['git_head']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        import hashlib
        report['tracked_diff_sha256']=hashlib.sha256(subprocess.check_output(['git','diff','HEAD','--binary'],cwd=ROOT)).hexdigest()
    except (OSError,subprocess.SubprocessError): pass
    (logs/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f"{report['status']} {report['seconds']}s; log: {logs/'run.log'}")
    if a.profile: print('profile:',logs/'profile.pstats.txt' if (logs/'profile.pstats.txt').exists() else 'unavailable (check stack traces)')
    return 0 if report['status']=='PASS' else 124 if timed_out else 1

if __name__=='__main__': raise SystemExit(main())
