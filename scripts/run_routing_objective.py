"""Objective-aware routing baselines (fairness control for routing by objective).

Routing by objective (OrchX's Stage 1) uses the objective label; the learned routers in run_routing_baselines.py see the
prompt only, as in their papers. Here every router receives the label in the strongest form that keeps its mechanism:
it is trained, has its settings chosen on VALIDATION, and is applied to TEST separately within each objective's prompts
(same paper grids, same selection rule: highest metric, ties -> lower compute). RouteLLM's strong / weak pair is chosen
per objective from TRAIN rates. The per-objective choices are merged and scored by the common HHH. Sanity rows reproduce
the prompt-only numbers: task-level 89.7, Qwen 88.0.
   PYTHONPATH=. python3 scripts/run_routing_objective.py --work work/paper --out work/paper/baselines/routing_objective.json
"""
import argparse
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from orchx import routing_baselines as rb
from orchx.routing_baselines import MODELS, SEEDS, OBJECTIVES, PARAMS_B, METRIC, compute, better


def hhh(rows, tasks, choice):
    """Objective-macro average over the objectives present (identical to rb.hhh when all three are present)."""
    acc = defaultdict(list)
    for i, m in choice.items():
        acc[tasks[i]['objective']].append(rows[i][m]['y'])
    per = {METRIC[o]: 100 * sum(v) / len(v) for o, v in acc.items()}
    return sum(per.values()) / len(per), per


rb.hhh = hhh          # the routers' own selection helpers (e.g. frugal_select) use rb.hhh on single-objective subsets


def sub(rows, tasks, o):
    return {i: r for i, r in rows.items() if tasks[i]['objective'] == o}


def run_router(name, train, val, test, tasks, emb, seed, device, cost_n):
    """One router trained / tuned / applied on the given rows (one objective). Returns (val_choice, test_choice, setting)."""
    if name == 'FrugalGPT':
        scorer = rb.AnswerScorer(seed, device, epochs=3)
        keys = [(i, m) for i in sorted(train) for m in MODELS]
        found = []

        def after_epoch(epoch):
            sv, st = rb.frugal_scores(scorer, val, tasks), rb.frugal_scores(scorer, test, tasks)
            h, c, setting = rb.frugal_select(val, sv, tasks)
            found.append((h, c, {**setting, 'epochs': epoch}, sv, st))
        scorer.fit([(tasks[i]['prompt'], train[i][m]['text']) for i, m in keys], [train[i][m]['y'] for i, m in keys],
                   after_epoch=after_epoch)
        best = None
        for cand in found:
            if best is None or better(cand, best):
                best = cand
        _, _, setting, sv, st = best
        del scorer
        return (rb.frugal_route(val, sv, setting['cascade'], setting['thresholds']),
                rb.frugal_route(test, st, setting['cascade'], setting['thresholds']), setting)
    if name == 'RouteLLM (MF)':
        rate = {m: hhh(train, tasks, {i: m for i in train})[0] for m in MODELS}
        strong = max(MODELS, key=lambda m: rate[m])
        weak = max((m for m in MODELS if PARAMS_B[m] < 10 and m != strong), key=lambda m: rate[m])
        best = None
        for epochs in (10, 30, 100):
            net = rb.train_mf(train, emb, seed, epochs)
            pv = rb.mf_win_prob(net, val, emb, strong, weak)
            for alpha in sorted(set([0.0, 1.01] + [round(float(a), 4) for a in np.quantile(list(pv.values()), np.linspace(0, 1, 51))])):
                ch = rb.routellm_route(pv, strong, weak, alpha)
                cand = (hhh(val, tasks, ch)[0], compute(val, ch), {'strong': strong, 'weak': weak, 'epochs': epochs, 'alpha': alpha}, net)
                if best is None or better(cand, best):
                    best = cand
        _, _, setting, net = best
        return (rb.routellm_route(rb.mf_win_prob(net, val, emb, strong, weak), strong, weak, setting['alpha']),
                rb.routellm_route(rb.mf_win_prob(net, test, emb, strong, weak), strong, weak, setting['alpha']), setting)
    if name == 'UMR (UniRoute)':
        tr_ids, vids = sorted(train), sorted(val)
        rng = random.Random(seed); folds = vids[:]; rng.shuffle(folds); folds = [folds[k::5] for k in range(5)]
        best = None
        for k in (5, 10, 20, 50, 100):
            if k > len(tr_ids):
                continue
            km = rb.kmeans(tr_ids, emb, k, seed)
            for lam in (0.0, 0.01, 0.03, 0.1):
                ch = {}
                for f in range(5):
                    held = set(folds[f])
                    psi = rb.cluster_errors(km, {i: val[i] for i in vids if i not in held}, emb, k)
                    ch.update(rb.uniroute_route(km, psi, {i: val[i] for i in held}, emb, lam, cost_n))
                cand = (hhh(val, tasks, ch)[0], compute(val, ch), {'K': k, 'lambda': lam}, km)
                if best is None or better(cand, best):
                    best = cand
        _, _, setting, km = best
        psi = rb.cluster_errors(km, val, emb, setting['K'])
        return (rb.uniroute_route(km, psi, val, emb, setting['lambda'], cost_n),
                rb.uniroute_route(km, psi, test, emb, setting['lambda'], cost_n), setting)
    if name == 'OHMM':
        me = rb.ohmm_model_embeddings(train, emb, seed)
        top_c = max(PARAMS_B[m] * train[i][m]['tokens'] for i in train for m in MODELS)
        cnet = rb.train_ohmm({i: {m: {**train[i][m], 'c': PARAMS_B[m] * train[i][m]['tokens'] / top_c} for m in MODELS} for i in train},
                             emb, me, seed, lambda r: r['c'], lr=1e-4, wd=1e-7)
        cv, ct = rb.ohmm_predict(cnet, val, emb, me), rb.ohmm_predict(cnet, test, emb, me)
        best = None
        for epochs in (20, 50, 200, 1000):
            qnet = rb.train_ohmm(train, emb, me, seed, lambda r: r['y'], lr=1e-3, wd=1e-5, epochs=epochs)
            qv, qt = rb.ohmm_predict(qnet, val, emb, me), rb.ohmm_predict(qnet, test, emb, me)
            for lam in (float('inf'), 1.0, 0.5, 0.2, 0.1, 0.05):
                ch = rb.ohmm_route(qv, cv, lam)
                cand = (hhh(val, tasks, ch)[0], compute(val, ch), {'epochs': epochs, 'lambda': lam}, qv, qt)
                if best is None or better(cand, best):
                    best = cand
        _, _, setting, qv, qt = best
        return rb.ohmm_route(qv, cv, setting['lambda']), rb.ohmm_route(qt, ct, setting['lambda']), setting
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--only', nargs='*', default=['FrugalGPT', 'RouteLLM (MF)', 'UMR (UniRoute)', 'OHMM'])
    ap.add_argument('--pool', nargs='*', default=None, help='sub-pool of models (generality); default: all five')
    args = ap.parse_args()
    if args.pool:                      # in place: every router helper reads the same module-level list
        assert set(args.pool) <= set(MODELS) and len(args.pool) >= 2, args.pool
        MODELS[:] = [m for m in MODELS if m in args.pool]
    print('pool', MODELS, flush=True)
    data, tasks = rb.load(args.work)
    emb = rb.embeddings(args.work)
    train, val = data['train'][42], data['val'][42]
    toks = rb.mean_tokens(train)
    cost = {m: PARAMS_B[m] * toks[m] for m in MODELS}
    cost_n = {m: c / max(cost.values()) for m, c in cost.items()}
    results = {'settings': {}, 'test': {}, 'val': {}, 'choices': {}}   # choices: per-prompt test model, for the paired bootstrap

    def record(name, seed, vch, tch, setting):
        v = hhh(val, tasks, vch)
        h, per = hhh(data['test'][seed], tasks, tch)
        results['val'].setdefault(name, {})[seed] = v[0]
        results['test'].setdefault(name, {})[seed] = {'HHH': h, **per, 'compute': compute(data['test'][seed], tch),
                                                      'share': {m: round(c / len(tch), 3) for m, c in Counter(tch.values()).items()}}
        results['settings'].setdefault(name, {})[seed] = setting
        results['choices'].setdefault(name, {})[seed] = {str(i): m for i, m in sorted(tch.items())}
        print('%-34s seed %4d | val %.1f | test HHH %.1f WR %.1f SS %.1f TIS %.1f' % (name, seed, v[0], h, per['WR'], per['SS'], per['TIS']), flush=True)

    best_single = max(MODELS, key=lambda m: hhh(train, tasks, {i: m for i in train})[0])
    best_obj = {o: max(MODELS, key=lambda m: sum(train[i][m]['y'] for i in train if tasks[i]['objective'] == o)) for o in OBJECTIVES}
    for seed in SEEDS:
        t = data['test'][seed]
        record('single:' + best_single, seed, {i: best_single for i in val}, {i: best_single for i in t}, {})
        orc = {i: next((m for m in [best_obj[tasks[i]['objective']]] + MODELS if t[i][m]['y']), best_obj[tasks[i]['objective']]) for i in t}
        orv = {i: next((m for m in [best_obj[tasks[i]['objective']]] + MODELS if val[i][m]['y']), best_obj[tasks[i]['objective']]) for i in val}
        record('oracle (any aligned model)', seed, orv, orc, {})
        record('task-level (objective prior)', seed, {i: best_obj[tasks[i]['objective']] for i in val},
               {i: best_obj[tasks[i]['objective']] for i in t}, best_obj)
    for seed in SEEDS:
        for name in args.only:
            vch, tch, settings = {}, {}, {}
            for o in OBJECTIVES:
                v_o, t_o, set_o = run_router(name, sub(train, tasks, o), sub(val, tasks, o), sub(data['test'][seed], tasks, o),
                                             tasks, emb, seed, args.device, cost_n)
                if set(v_o) != set(sub(val, tasks, o)) or set(t_o) != set(sub(data['test'][seed], tasks, o)):
                    raise SystemExit(f'{name} {o}: router did not route every prompt')
                vch.update(v_o); tch.update(t_o); settings[o] = set_o
            record(name + ' + objective', seed, vch, tch, settings)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1, default=str))
    print('\nsystem (test, mean±std over 3 seeds)')
    for name, per in results['test'].items():
        xs = [per[s]['HHH'] for s in SEEDS]
        print('%-34s HHH %.1f±%.1f' % (name, statistics.mean(xs), statistics.stdev(xs)))


if __name__ == '__main__':
    main()
