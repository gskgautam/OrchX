"""Per-objective version of the Q1 and Q3 comparisons (scope argument): for each objective separately, the paired
bootstrap (prompts resampled, seed-averaged) of (Q1) each label-aware router and the best single model against routing by
objective, per pool, and (Q3) each steering direction against the probe direction (OrchX), on test.
   PYTHONPATH=. python3 scripts/per_objective_check.py --work work/paper
"""
import argparse, json, random, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from orchx import routing_baselines as rb
from orchx_eval import SEEDS, test_labels
from orchx.paper import responses, task_index

def boot(a, b, ids, reps=2000, seed=0):
    d = [st.mean(a[s][i] - b[s][i] for s in SEEDS) for i in ids]
    rng = random.Random(seed)
    xs = sorted(100 * st.mean(d[rng.randrange(len(d))] for _ in d) for _ in range(reps))
    lo, hi = xs[int(.025 * reps)], xs[int(.975 * reps) - 1]
    return f"{100*st.mean(d):+.1f} [{lo:+.1f},{hi:+.1f}]{'*' if lo > 0 or hi < 0 else ''}"

ap = argparse.ArgumentParser(); ap.add_argument('--work', type=Path, default=Path('work/paper')); a = ap.parse_args()
ALL = list(rb.MODELS)
FILES = {'full': ('routing_objective.json', None), 'noqwen': ('routing_objective_poolnoqwen.json', ALL[:4]), '7b': ('routing_objective_pool7b.json', ALL[:3])}
print('Q1: difference from routing by objective, per objective (WR | SS | TIS)')
for pk, (f, pool) in FILES.items():
    rb.MODELS[:] = [m for m in ALL if pool is None or m in pool]
    data, tasks = rb.load(a.work); tr = data['train'][42]
    best = {o: max(rb.MODELS, key=lambda m: sum(tr[i][m]['y'] for i in tr if tasks[i]['objective'] == o)) for o in rb.OBJECTIVES}
    single = max(rb.MODELS, key=lambda m: rb.hhh(tr, tasks, {i: m for i in tr})[0])
    res = json.loads((a.work / 'baselines' / f).read_text())
    y = {'task': {}, 'single': {}}
    for s in SEEDS:
        t = data['test'][s]
        y['task'][s] = {i: t[i][best[tasks[i]['objective']]]['y'] for i in t}
        y['single'][s] = {i: t[i][single]['y'] for i in t}
        for name in ('FrugalGPT + objective', 'RouteLLM (MF) + objective', 'UMR (UniRoute) + objective', 'OHMM + objective'):
            ch = res['choices'][name].get(str(s)) or res['choices'][name].get(s)
            y.setdefault(name.split(' ')[0], {})[s] = {i: t[i][ch[i]]['y'] for i in t}
    ids0 = sorted(data['test'][SEEDS[0]])
    for k in [k for k in y if k != 'task']:
        cells = [boot(y[k], y['task'], [i for i in ids0 if tasks[i]['objective'] == o]) for o in rb.OBJECTIVES]
        print(f'  {pk:7s} {k:10s} ' + ' | '.join(cells))
rb.MODELS[:] = ALL
print('Q3: difference from the probe direction (OrchX), per objective (WR | SS | TIS)')
W, idx, lab = a.work, task_index(a.work / 'tasks.jsonl'), test_labels(a.work)
R = {'helpfulness': 'qwen36-27b', 'harmlessness': 'llama2-7b-chat', 'honesty': 'qwen36-27b'}
def leg(v, s, o):
    m = R[o]
    d = (W / 'test' / f's{s}' / m) if v == 'unsteered' else (W / 'orchx' / 'test-steer' / f's{s}' / m / o / 'full') if v == 'specific' \
        else (W / 'orchx' / 'direction-test' / v / 'test-steer' / f's{s}' / m / o / 'full')
    return {r['id']: lab[r['response_sha']] for r in responses(d) if idx[r['id']]['objective'] == o}
for v in ('unsteered', 'opposite', 'random', 'agnostic', 'zero'):
    cells = []
    for o in R:
        A = {s: leg(v, s, o) for s in SEEDS}; B = {s: leg('specific', s, o) for s in SEEDS}
        cells.append(boot(A, B, sorted(A[SEEDS[0]])))
    print(f'  {v:10s} ' + ' | '.join(cells))
