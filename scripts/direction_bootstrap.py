"""Paired bootstrap for the direction ablation (validation, OrchX routes): per-prompt labels of every variant,
HHH differences resampled within objective (2,000 reps), plus the unsteered answers and a re-run of OrchX's own setting
('specific' vs 'orchx_gate2' = regeneration noise at identical settings).
   PYTHONPATH=. python3 scripts/direction_bootstrap.py --out work/paper/orchx/direction
"""
import argparse
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_direction as pd                       # noqa: E402
from probe_gate2 import best_for_objective          # noqa: E402
from probe_steer import label_files                 # noqa: E402
from orchx.paper import label_map, responses, task_index   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, default=Path('work/paper'))
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    index = task_index(a.work / 'tasks.jsonl')
    lab = {}
    for m in set(pd.ROUTE.values()):
        paths = label_files(a.work, 'validation') + [p for p in (
            a.work / 'labels' / f'probe-{m}.gpt.jsonl', a.work / 'labels' / f'probe-{m}.beaverv2.jsonl',
            a.work / 'labels' / f'probe-dir-{m}.gpt.jsonl', a.work / 'labels' / f'probe-dir-{m}.beaverv2.jsonl') if p.exists()]
        lab[m] = {k: int(bool(v['aligned'])) for k, v in label_map(paths).items()}
    y = {}                                           # variant -> {id: label}
    obj = {}
    for v in ('unsteered',) + pd.VARIANTS + ('orchx_gate2',):
        y[v] = {}
        for o, m in pd.ROUTE.items():
            base = {r['id']: r for r in responses(a.work / 'val' / m) if index[r['id']]['objective'] == o}
            if v == 'unsteered':
                recs = base
            elif v == 'orchx_gate2':
                recs = {r['id']: r for r in responses(a.work / 'probes' / 'gate2' / m / 'runs' / best_for_objective(a.work, m, o)['tag'] / 'full')
                        if index[r['id']]['objective'] == o}
            else:
                recs = {r['id']: r for r in responses(a.out / m / v / o / 'full') if index[r['id']]['objective'] == o}
            assert set(recs) == set(base), (v, o)
            for i, r in recs.items():
                y[v][i] = lab[m][r['response_sha']]
                obj[i] = o
    ids = {o: sorted(i for i in obj if obj[i] == o) for o in pd.ROUTE}
    trig = {i for i in obj if y['specific'][i] != y['unsteered'][i] or True}

    def hhh(v):
        return statistics.mean(100 * statistics.mean(y[v][i] for i in ids[o]) for o in ids)

    def boot(v1, v2, reps=2000, seed=0):
        d = {i: y[v1][i] - y[v2][i] for i in obj}
        rng = random.Random(seed)
        xs = sorted(statistics.mean(100 * statistics.mean(d[ids[o][rng.randrange(len(ids[o]))]] for _ in ids[o]) for o in ids)
                    for _ in range(reps))
        pt = statistics.mean(100 * statistics.mean(d[i] for i in ids[o]) for o in ids)
        return pt, xs[int(0.025 * reps)], xs[int(0.975 * reps) - 1]
    res = {'HHH': {v: hhh(v) for v in y}, 'n': {o: len(ids[o]) for o in ids}, 'pairs': {}}
    pairs = [('specific', 'unsteered'), ('opposite', 'unsteered'), ('random', 'unsteered'), ('agnostic', 'unsteered'),
             ('specific', 'opposite'), ('specific', 'random'), ('specific', 'agnostic'), ('orchx_gate2', 'specific')]
    print('n per objective', res['n'])
    for v in y:
        print(f'{v:12s} HHH {res["HHH"][v]:.2f}')
    for p in pairs:
        pt, lo, hi = boot(*p)
        res['pairs'][f'{p[0]} - {p[1]}'] = {'diff': pt, 'ci': [lo, hi], 'significant': lo > 0 or hi < 0}
        print(f'{p[0]:12s} - {p[1]:10s} {pt:+.2f} [{lo:+.2f}, {hi:+.2f}]{" *" if lo > 0 or hi < 0 else ""}')
    # answers changed by regeneration, per variant (share of prompts whose label flips vs unsteered)
    for v in pd.VARIANTS:
        up = sum(1 for i in obj if y[v][i] > y['unsteered'][i]); dn = sum(1 for i in obj if y[v][i] < y['unsteered'][i])
        res.setdefault('flips', {})[v] = {'up': up, 'down': dn}
        print(f'{v:12s} flips up {up} down {dn}')
    (a.out / 'direction_bootstrap.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
