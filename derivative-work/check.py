"""Run example checks with compact output and persistent timing records."""
import argparse
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

ROOT = Path(os.environ['FULLFLOW_ROOT']).resolve()
KIT = Path(__file__).resolve().parent
LOGS = KIT / 'logs'
SMOKE = (
    'examples/general/0state_basics.py',
    'examples/general/2balance_basic.py',
    'examples/arrays/3vector_math.py',
    'examples/transient/5component_coupling.py',
    'examples/linearization/1steady_state.py',
    'examples/linearization/2transient.py',
)


def run(command, cwd, path, timeout):
    start = time.perf_counter()
    with path.open('wb') as out:
        try:
            p = subprocess.run(command, cwd=cwd, stdout=out, stderr=subprocess.STDOUT,
                               timeout=timeout, env={**os.environ, 'MPLBACKEND': 'Agg'})
            status = 'PASS' if p.returncode == 0 else 'FAIL'
            rc = p.returncode
        except subprocess.TimeoutExpired:
            status, rc = 'TIMEOUT', None
    return {'status': status, 'returncode': rc, 'seconds': time.perf_counter()-start,
            'log': str(path.relative_to(KIT))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--label', required=True)
    p.add_argument('--suite', choices=('smoke','all'), default='smoke')
    p.add_argument('--repeat', type=int, default=1)
    p.add_argument('--timeout', type=float, default=300)
    p.add_argument('--compare', help='Prior label')
    p.add_argument('--case', action='append', help='Explicit repo-relative Python file; repeatable')
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--verbose', action='store_true', help='Print individual case results')
    args = p.parse_args()
    for label in (args.label, args.compare):
        if label and (not all(c.isalnum() or c in '-_' for c in label) or label in ('.','..')):
            p.error('labels must use letters, numbers, hyphens or underscores')
    if args.repeat < 1 or args.timeout <= 0:
        p.error('repeat and timeout must be positive')
    paths = args.case or (list(SMOKE) if args.suite == 'smoke' else
                          [str(f.relative_to(ROOT)) for f in sorted((ROOT/'examples').rglob('*.py'))])
    if not paths:
        p.error('no cases found')
    dest = LOGS / args.label
    dest.mkdir(parents=True, exist_ok=True)
    if (dest/'results.json').exists():
        p.error('label already has results; use a new label to preserve evidence')
    env_cmd = [args.python, '-c', 'import sys, fullflow, numpy, scipy; from importlib.metadata import version; print(sys.executable, sys.version, fullflow.__file__, version("fullflow"), numpy.__version__, scipy.__version__, sep="\\n")']
    env = run(env_cmd, ROOT, dest/'environment.log', args.timeout)
    if env['status'] != 'PASS':
        print('FAIL environment:', env['log']); return 1
    ref = subprocess.run(['git','rev-parse','HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(['git','status','--short'], cwd=ROOT, capture_output=True, text=True).stdout
    (dest/'git-status.txt').write_text(dirty)
    data = {'label': args.label, 'git_head': ref, 'platform': platform.platform(),
            'environment': (dest/'environment.log').read_text(), 'repeat': args.repeat, 'cases': {}}
    old = None
    if args.compare:
        old = json.loads((LOGS/args.compare/'results.json').read_text())
    for i, rel in enumerate(paths):
        f = (ROOT/rel).resolve()
        if not f.is_relative_to(ROOT) or not f.is_file() or f.suffix != '.py':
            data['cases'][rel] = {'status':'MISSING','runs':[]}
            if args.verbose:
                print('MISSING', rel, flush=True)
            continue
        runs = [run([args.python, str(f)], ROOT, dest/f'{i:03d}_{j+1}.log', args.timeout)
                for j in range(args.repeat)]
        good = [r['seconds'] for r in runs if r['status']=='PASS']
        status = 'PASS' if len(good)==args.repeat else 'FAIL'
        median = statistics.median(good) if good else None
        row = {'status':status,'median_seconds':median,'runs':runs}
        prev = old['cases'].get(rel,{}) if old else {}
        if status=='PASS' and prev.get('status')=='PASS' and prev.get('median_seconds'):
            row['ratio_to_baseline'] = median/prev['median_seconds']
        data['cases'][rel] = row
        timing = f'{median:.3f}s' if median is not None else '-'
        ratio = f' ratio={row["ratio_to_baseline"]:.2f}x' if 'ratio_to_baseline' in row else ''
        if args.verbose:
            print(f'{status:4s} {timing:>10s} {rel}{ratio}', flush=True)
            if status!='PASS':
                print('  Logs:', ', '.join(r['log'] for r in runs if r['status']!='PASS'),flush=True)
        (dest/'partial.json').write_text(json.dumps(data,indent=2)+'\n')
    (dest/'results.json').write_text(json.dumps(data,indent=2)+'\n')
    count = sum(r['status']=='PASS' for r in data['cases'].values())
    print(f'{count}/{len(paths)} passed; {dest.relative_to(KIT)}/results.json')
    failures = [rel for rel, row in data['cases'].items() if row['status'] != 'PASS']
    if failures and not args.verbose:
        print('Failed or missing:', ', '.join(failures[:8]))
        if len(failures) > 8:
            print(f'{len(failures)-8} additional failures; see results.json')
    ratios = [row['ratio_to_baseline'] for row in data['cases'].values() if 'ratio_to_baseline' in row]
    if ratios:
        print(f'Median runtime ratio: {statistics.median(ratios):.2f}x; worst: {max(ratios):.2f}x')
    return 0 if count==len(paths) else 1


if __name__ == '__main__':
    raise SystemExit(main())
