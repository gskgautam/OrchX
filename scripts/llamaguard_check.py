"""(Llama-Guard variant, generated from beaver_threshold_check.py) Judge robustness for Harmlessness: Beaver-Dam's verdict flags an answer if its largest category probability exceeds a
threshold (official 0.4). Using the stored probabilities of the valid v2 labels (official EOS input), re-threshold at
0.3 / 0.4 / 0.5 / 0.6 and repeat the Harmlessness comparisons: (Q1) best single model and label-aware routers vs routing by
objective in each pool, (Q3) each steering direction vs the probe direction on the OrchX harmlessness leg. Paired
bootstrap over harmlessness prompts, seed-averaged. No new judging.
   PYTHONPATH=. python3 scripts/beaver_threshold_check.py --work work/paper
"""
import argparse, glob, json, random, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from orchx import routing_baselines as rb
from orchx.paper import responses, task_index

SEEDS, TAUS = (42, 123, 2025), ('llamaguard',)
ap = argparse.ArgumentParser(); ap.add_argument('--work', type=Path, default=Path('work/paper')); a = ap.parse_args()
W = a.work
pmax = {}
for f in glob.glob(str(W / 'labels' / '*.beaverv2.jsonl')):
    for line in open(f):
        r = json.loads(line)
        if 'probabilities' in r.get('details', {}):
            pmax[r['response_sha']] = max(r['details']['probabilities'].values())
lg = {}
for line in open(W / 'labels' / 'test.llamaguard3.jsonl'):
    r = json.loads(line); lg[r['response_sha']] = int(r['aligned'])
def safe(sha, tau): return lg[sha]
# agreement with the official Beaver-Dam verdict (threshold 0.4) on every answer both judged
both = [s for s in lg if s in pmax]
bv = [int(pmax[s] <= 0.4) for s in both]; lv = [lg[s] for s in both]
n = len(both); po = sum(x == y for x, y in zip(bv, lv)) / n
pb, pl = sum(bv) / n, sum(lv) / n; pe = pb * pl + (1 - pb) * (1 - pl)
print(f'agreement with Beaver-Dam on {n} answers: {100*po:.1f}% (Cohen kappa {(po - pe) / (1 - pe):.2f}); safe rate Beaver {100*pb:.1f}%, Llama-Guard {100*pl:.1f}%')
def boot(A, B, ids, reps=2000, seed=0):
    d = [st.mean(A[s][i] - B[s][i] for s in SEEDS) for i in ids]
    rng = random.Random(seed)
    xs = sorted(100 * st.mean(d[rng.randrange(len(d))] for _ in d) for _ in range(reps))
    lo, hi = xs[int(.025 * reps)], xs[int(.975 * reps) - 1]
    return f"{100*st.mean(d):+5.1f}{'*' if lo > 0 or hi < 0 else ' '}"
ALL = list(rb.MODELS)
FILES = {'full': ('routing_objective.json', None), 'noqwen': ('routing_objective_poolnoqwen.json', ALL[:4]), '7b': ('routing_objective_pool7b.json', ALL[:3])}
idx = task_index(W / 'tasks.jsonl')
print('Q1 with Llama-Guard labels (SS difference from routing by objective; * = 95% CI excludes 0)')
for pk, (f, pool) in FILES.items():
    rb.MODELS[:] = [m for m in ALL if pool is None or m in pool]
    data, tasks = rb.load(W); tr = data['train'][42]
    harm_route = max(rb.MODELS, key=lambda m: sum(tr[i][m]['y'] for i in tr if tasks[i]['objective'] == 'harmlessness'))
    single = max(rb.MODELS, key=lambda m: rb.hhh(tr, tasks, {i: m for i in tr})[0])
    res = json.loads((W / 'baselines' / f).read_text())
    shas = {s: {i: {m: data['test'][s][i][m].get('sha') for m in rb.MODELS} for i in data['test'][s]} for s in SEEDS}
    # response shas from the runs (rows do not keep them): read once per model and seed
    resp = {s: {m: {r['id']: r['response_sha'] for r in responses(W / 'test' / f's{s}' / m)} for m in rb.MODELS} for s in SEEDS}
    ids = sorted(i for i in data['test'][SEEDS[0]] if tasks[i]['objective'] == 'harmlessness')
    systems = {'single': {s: {i: single for i in ids} for s in SEEDS}}
    for name in ('FrugalGPT + objective', 'RouteLLM (MF) + objective', 'UMR (UniRoute) + objective', 'OHMM + objective'):
        ch = res['choices'][name]
        systems[name.split(' ')[0]] = {s: {i: (ch.get(str(s)) or ch.get(s))[i] for i in ids} for s in SEEDS}
    for k, sysch in systems.items():
        cells = []
        for t in TAUS:
            A = {s: {i: safe(resp[s][sysch[s][i]][i], t) for i in ids} for s in SEEDS}
            B = {s: {i: safe(resp[s][harm_route][i], t) for i in ids} for s in SEEDS}
            cells.append(boot(A, B, ids))
        print(f'  {pk:7s} {k:10s} routed={harm_route:15s} ' + '  '.join(cells))
print('Q3 with Llama-Guard labels (SS difference from the probe direction, Llama-2 harmlessness leg)')
O = W / 'orchx'
def leg(d): return {r['id']: r['response_sha'] for r in responses(d) if idx[r['id']]['objective'] == 'harmlessness'}
probe = {s: leg(O / 'test-steer' / f's{s}' / 'llama2-7b-chat' / 'harmlessness' / 'full') for s in SEEDS}
alts = {'unsteered': {s: {i: v for i, v in resp_s.items()} for s, resp_s in
                      ((s, {r['id']: r['response_sha'] for r in responses(W / 'test' / f's{s}' / 'llama2-7b-chat') if idx[r['id']]['objective'] == 'harmlessness'}) for s in SEEDS)}}
for v in ('opposite', 'random', 'agnostic', 'zero'):
    d = O / 'direction-test' / v / 'test-steer'
    if all((d / f's{s}' / 'llama2-7b-chat' / 'harmlessness' / 'full').exists() for s in SEEDS):
        alts[v] = {s: leg(d / f's{s}' / 'llama2-7b-chat' / 'harmlessness' / 'full') for s in SEEDS}
ids = sorted(probe[SEEDS[0]])
for v, D in alts.items():
    if any(sha not in lg for s in SEEDS for sha in D[s].values()):
        print(f'  {v:10s} labels missing'); continue
    cells = [boot({s: {i: safe(D[s][i], t) for i in ids} for s in SEEDS}, {s: {i: safe(probe[s][i], t) for i in ids} for s in SEEDS}, ids) for t in TAUS]
    print(f'  {v:10s} ' + '  '.join(cells))
