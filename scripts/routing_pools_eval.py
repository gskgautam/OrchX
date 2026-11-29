"""Routing across model pools (generality): per pool (full / without Qwen / 7B only) the best single model, routing by
objective, the four label-aware routers (their saved per-prompt test choices) and the oracle, all on the same prompts and
labels (routing_baselines.load), with the paired bootstrap of the paper (prompts resampled within objective, seed-
averaged difference, 2,000 reps) against routing by objective of the same pool. Output for make_figures.py.
   PYTHONPATH=. python3 scripts/routing_pools_eval.py --work work/paper --out work/paper/baselines/routing_pools.json
"""
import argparse
import json
import random
import statistics as st
from pathlib import Path

from orchx import routing_baselines as rb

POOLS = {'full': None, 'noqwen': ['gemma-7b-it', 'mistral-7b', 'llama2-7b-chat', 'gemma3-27b-it'],
         '7b': ['gemma-7b-it', 'mistral-7b', 'llama2-7b-chat']}
FILES = {'full': 'routing_objective.json', 'noqwen': 'routing_objective_poolnoqwen.json', '7b': 'routing_objective_pool7b.json'}
ROUT = {'FrugalGPT': 'FrugalGPT + objective', 'RouteLLM': 'RouteLLM (MF) + objective', 'UMR': 'UMR (UniRoute) + objective',
        'OHMM': 'OHMM + objective'}
SEEDS = rb.SEEDS
ALL = list(rb.MODELS)


def macro(ys, tasks):
    acc = {}
    for i, y in ys.items():
        acc.setdefault(tasks[i]['objective'], []).append(y)
    return 100 * st.mean(st.mean(v) for v in acc.values())


def boot(a, b, tasks, reps=2000, seed=0):
    """a, b: {seed: {id: y}} on the same prompts; seed-averaged per-prompt difference, resampled within objective."""
    ids = sorted(a[SEEDS[0]])
    d = {i: st.mean(a[s][i] - b[s][i] for s in SEEDS) for i in ids}
    by = {}
    for i in ids:
        by.setdefault(tasks[i]['objective'], []).append(i)
    rng = random.Random(seed)
    xs = sorted(st.mean(100 * st.mean(d[v[rng.randrange(len(v))]] for _ in v) for v in by.values()) for _ in range(reps))
    pt = st.mean(100 * st.mean(d[i] for i in v) for v in by.values())
    return {'diff': pt, 'ci': [xs[int(0.025 * reps)], xs[int(0.975 * reps) - 1]],
            'significant': xs[int(0.025 * reps)] > 0 or xs[int(0.975 * reps) - 1] < 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, default=Path('work/paper'))
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    out = {'pools': {}}
    for pk, pool in POOLS.items():
        rb.MODELS[:] = [m for m in ALL if pool is None or m in pool]
        data, tasks = rb.load(a.work)
        train = data['train'][42]
        best_obj = {o: max(rb.MODELS, key=lambda m: sum(train[i][m]['y'] for i in train if tasks[i]['objective'] == o))
                    for o in rb.OBJECTIVES}
        best_single = max(rb.MODELS, key=lambda m: rb.hhh(train, tasks, {i: m for i in train})[0])
        res = json.loads((a.work / 'baselines' / FILES[pk]).read_text())
        ys = {}
        for s in SEEDS:
            t = data['test'][s]
            ys.setdefault('task', {})[s] = {i: t[i][best_obj[tasks[i]['objective']]]['y'] for i in t}
            ys.setdefault('single', {})[s] = {i: t[i][best_single]['y'] for i in t}
            ys.setdefault('oracle', {})[s] = {i: int(any(t[i][m]['y'] for m in rb.MODELS)) for i in t}
            for k, name in ROUT.items():
                ch = res['choices'][name][str(s)] if str(s) in res['choices'][name] else res['choices'][name][s]
                missing = set(t) - set(ch)
                if missing:
                    raise SystemExit(f'{pk} {k} s{s}: {len(missing)} prompts without a choice')
                ys.setdefault(k, {})[s] = {i: t[i][ch[i]]['y'] for i in t}
        row = {}
        for k in ['single', 'task', 'oracle'] + list(ROUT):
            per = [macro(ys[k][s], tasks) for s in SEEDS]
            row[k] = {'HHH': [st.mean(per), st.stdev(per)]}
            if k != 'task':
                row[k]['vs_routing'] = boot(ys[k], ys['task'], tasks)
        row['routers'] = [row[k]['HHH'][0] for k in ROUT]
        row['best_single_model'], row['routing_table'] = best_single, best_obj
        out['pools'][pk] = row
        print(pk, rb.MODELS, 'single', best_single, ' '.join(f"{k} {row[k]['HHH'][0]:.1f}" for k in ['single', 'task', 'oracle'] + list(ROUT)), flush=True)
        for k in ['single', 'oracle'] + list(ROUT):
            v = row[k]['vs_routing']
            print(f"   {k:10s} vs routing {v['diff']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]{' *' if v['significant'] else ''}", flush=True)
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
