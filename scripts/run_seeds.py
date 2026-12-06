"""Train the final recipe with several seeds side by side (CPU), then summarize.

    python scripts/run_seeds.py                 # seeds 0-4, 5 at a time
    python scripts/run_seeds.py --seeds 0 1 2 --jobs 2

Each seed writes runs/seed_<n>/ (log, history, best/last model, predictions, metrics).
A seed that already finished is skipped; an interrupted one continues from its last epoch.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def finished(seed, epochs):
    m = ROOT / 'runs' / f'seed_{seed}' / 'metrics.json'
    return m.exists() and json.loads(m.read_text(encoding='utf-8')).get('epochs') == epochs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--jobs', type=int, default=5, help='runs at the same time')
    ap.add_argument('--threads', type=int, default=2, help='CPU threads per run')
    ap.add_argument('--epochs', type=int, default=100)
    args = ap.parse_args()

    flags = getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0)  # keep the PC usable (Windows)
    todo = [s for s in args.seeds if not finished(s, args.epochs)]
    print(f'seeds to train: {todo} (already done: {sorted(set(args.seeds) - set(todo))})', flush=True)
    running = {}
    t0 = time.time()
    while todo or running:
        while todo and len(running) < args.jobs:
            s = todo.pop(0)
            out = ROOT / 'runs' / f'seed_{s}'
            out.mkdir(parents=True, exist_ok=True)
            log = open(out / 'train.log', 'a', encoding='utf-8')
            cmd = [sys.executable, str(ROOT / 'scripts' / 'train.py'), '--seed', str(s),
                   '--epochs', str(args.epochs), '--threads', str(args.threads)]
            running[s] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, creationflags=flags), log)
            print(f'started seed {s}', flush=True)
        time.sleep(5)
        for s, (proc, log) in list(running.items()):
            if proc.poll() is not None:
                log.close()
                del running[s]
                print(f'seed {s} ended with code {proc.returncode} after {(time.time() - t0) / 60:.1f} min', flush=True)

    subprocess.run([sys.executable, str(ROOT / 'scripts' / 'summarize_runs.py')], check=False)


if __name__ == '__main__':
    main()
