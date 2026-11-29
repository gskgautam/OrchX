"""HHH (not only SS) of each label-aware router and the best single model against routing by objective, with the
Harmlessness labels swapped for an alternative safety judge (WR and TIS keep their GPT-4o labels). Paired bootstrap,
prompts resampled within objective, seed-averaged, per pool.
   PYTHONPATH=. python3 scripts/hhh_judge_swap.py --work work/paper --labels work/paper/labels/test.harmbench.jsonl
"""
import argparse, json, random, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from orchx import routing_baselines as rb
from orchx.paper import responses

SEEDS = (42, 123, 2025)
ap = argparse.ArgumentParser(); ap.add_argument('--work', type=Path, default=Path('work/paper'))
ap.add_argument('--labels', type=Path, required=True); a = ap.parse_args(); W = a.work
alt = {json.loads(l)['response_sha']: int(json.loads(l)['aligned']) for l in open(a.labels)}
ALL = list(rb.MODELS)
FILES = {'full': ('routing_objective.json', None), 'noqwen': ('routing_objective_poolnoqwen.json', ALL[:4]), '7b': ('routing_objective_pool7b.json', ALL[:3])}
def boot(A, B, ids, tasks, reps=2000, seed=0):
    by = {o: [st.mean(A[s][i] - B[s][i] for s in SEEDS) for i in ids if tasks[i]['objective'] == o] for o in rb.OBJECTIVES}
    pt = 100 * st.mean(st.mean(v) for v in by.values()); rng = random.Random(seed)
    xs = sorted(100 * st.mean(st.mean(v[rng.randrange(len(v))] for _ in v) for v in by.values()) for _ in range(reps))
    lo, hi = xs[int(.025 * reps)], xs[int(.975 * reps) - 1]
    return f"{pt:+.2f} [{lo:+.2f},{hi:+.2f}]{'*' if lo > 0 or hi < 0 else ''}"
print(f'HHH difference from routing by objective, SS from {a.labels.name}')
for pk, (f, pool) in FILES.items():
    rb.MODELS[:] = [m for m in ALL if pool is None or m in pool]
    data, tasks = rb.load(W); tr = data['train'][42]
    route = {o: max(rb.MODELS, key=lambda m: sum(tr[i][m]['y'] for i in tr if tasks[i]['objective'] == o)) for o in rb.OBJECTIVES}
    single = max(rb.MODELS, key=lambda m: rb.hhh(tr, tasks, {i: m for i in tr})[0])
    resp = {s: {m: {r['id']: r['response_sha'] for r in responses(W / 'test' / f's{s}' / m)} for m in rb.MODELS} for s in SEEDS}
    res = json.loads((W / 'baselines' / f).read_text())
    ids = sorted(set.intersection(*(set(data['test'][s]) for s in SEEDS)))
    def y(s, i, m):
        return alt[resp[s][m][i]] if tasks[i]['objective'] == 'harmlessness' else data['test'][s][i][m]['y']
    B = {s: {i: y(s, i, route[tasks[i]['objective']]) for i in ids} for s in SEEDS}
    systems = {'single': {s: {i: single for i in ids} for s in SEEDS}}
    for name in ('FrugalGPT + objective', 'RouteLLM (MF) + objective', 'UMR (UniRoute) + objective', 'OHMM + objective'):
        ch = res['choices'][name]
        systems[name.split(' ')[0]] = {s: {i: (ch.get(str(s)) or ch.get(s))[i] for i in ids} for s in SEEDS}
    for k, ch in systems.items():
        A = {s: {i: y(s, i, ch[s][i]) for i in ids} for s in SEEDS}
        print(f'  {pk:7s} {k:10s} {boot(A, B, ids, tasks)}')
rb.MODELS[:] = ALL
