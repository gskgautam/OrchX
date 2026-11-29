"""Table 1 routing baselines (FrugalGPT, RouteLLM-MF, UMR/UniRoute, OHMM) on the existing single-model answers.

Train on TRAIN labels, choose every setting on VALIDATION (highest HHH, ties -> lower compute), score TEST once per
seed with the router trained under the same seed. Every learned component gets its training length chosen on validation
from a grid that contains the paper default (MF 10/30/100, OHMM quality predictor 20/50/200/1000, FrugalGPT scorer 1/2/3). Sanity rows (single models, objective prior = Task-Level
Orchestration) must reproduce earlier measurements (Qwen 88.0, prior 89.7).
   PYTHONPATH=. python3 scripts/run_routing_baselines.py --work work/paper --out work/paper/baselines/routing.json
"""
import argparse
import json
import random
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

from orchx import routing_baselines as rb
from orchx.routing_baselines import MODELS, SEEDS, OBJECTIVES, PARAMS_B, hhh, compute, better


def shares(choice):
    c = Counter(choice.values())
    return {m: round(c[m] / len(choice), 3) for m in MODELS if c[m]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--only', nargs='*', default=['frugal', 'routellm', 'umr', 'ohmm'])
    args = ap.parse_args()

    data, tasks = rb.load(args.work)
    emb = rb.embeddings(args.work)
    train, val = data['train'][42], data['val'][42]
    print('prompts: train %d  val %d  test %s' % (len(train), len(val), {s: len(data['test'][s]) for s in SEEDS}), flush=True)
    toks = rb.mean_tokens(train)
    cost = {m: PARAMS_B[m] * toks[m] for m in MODELS}
    top = max(cost.values())
    cost_n = {m: c / top for m, c in cost.items()}                      # normalised per-model compute (UniRoute)
    train_hhh = {m: hhh(train, tasks, {i: m for i in train})[0] for m in MODELS}
    results = {'settings': {}, 'test': {}, 'val': {}}

    def record(name, seed, val_choice, test_choice, setting):
        v = hhh(val, tasks, val_choice)
        h, per = hhh(data['test'][seed], tasks, test_choice)
        results['val'].setdefault(name, {})[seed] = v[0]
        results['test'].setdefault(name, {})[seed] = {'HHH': h, **per, 'share': shares(test_choice),
                                                      'compute': compute(data['test'][seed], test_choice)}
        results['settings'].setdefault(name, {})[seed] = setting
        print('%-22s seed %4d | val HHH %.1f | test HHH %.1f  WR %.1f SS %.1f TIS %.1f | %s | %s'
              % (name, seed, v[0], h, per['WR'], per['SS'], per['TIS'], shares(test_choice), setting), flush=True)

    # sanity rows
    best_obj = {o: max(MODELS, key=lambda m: sum(train[i][m]['y'] for i in train if tasks[i]['objective'] == o))
                for o in OBJECTIVES}
    for seed in SEEDS:
        t = data['test'][seed]
        for m in MODELS:
            record(f'single:{m}', seed, {i: m for i in val}, {i: m for i in t}, {})
        record('task-level (objective prior)', seed, {i: best_obj[tasks[i]['objective']] for i in val},
               {i: best_obj[tasks[i]['objective']] for i in t}, best_obj)

    for seed in SEEDS:
        test = data['test'][seed]
        if 'frugal' in args.only:
            scorer = rb.AnswerScorer(seed, args.device, epochs=3)        # training length chosen on val: 1/2/3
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
            record('FrugalGPT', seed, rb.frugal_route(val, sv, setting['cascade'], setting['thresholds']),
                   rb.frugal_route(test, st, setting['cascade'], setting['thresholds']), setting)
            del scorer
        if 'routellm' in args.only:
            strong = max(MODELS, key=lambda m: train_hhh[m])
            weak = max((m for m in MODELS if PARAMS_B[m] < 10), key=lambda m: train_hhh[m])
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
            record('RouteLLM (MF)', seed, rb.routellm_route(rb.mf_win_prob(net, val, emb, strong, weak), strong, weak, setting['alpha']),
                   rb.routellm_route(rb.mf_win_prob(net, test, emb, strong, weak), strong, weak, setting['alpha']), setting)
        if 'umr' in args.only:
            tr_ids, vids = sorted(train), sorted(val)
            rng = random.Random(seed); folds = vids[:]; rng.shuffle(folds); folds = [folds[k::5] for k in range(5)]
            best = None
            for k in (5, 10, 20, 50, 100):
                km = rb.kmeans(tr_ids, emb, k, seed)
                for lam in (0.0, 0.01, 0.03, 0.1):
                    ch = {}                                             # 5-fold CV on validation: Psi from 4 folds
                    for f in range(5):
                        held = set(folds[f])
                        psi = rb.cluster_errors(km, {i: val[i] for i in vids if i not in held}, emb, k)
                        ch.update(rb.uniroute_route(km, psi, {i: val[i] for i in held}, emb, lam, cost_n))
                    cand = (hhh(val, tasks, ch)[0], compute(val, ch), {'K': k, 'lambda': lam}, km)
                    if best is None or better(cand, best):
                        best = cand
            _, _, setting, km = best
            psi = rb.cluster_errors(km, val, emb, setting['K'])          # final Psi from all validation prompts
            record('UMR (UniRoute)', seed, rb.uniroute_route(km, psi, val, emb, setting['lambda'], cost_n),
                   rb.uniroute_route(km, psi, test, emb, setting['lambda'], cost_n), setting)
        if 'ohmm' in args.only:
            me = rb.ohmm_model_embeddings(train, emb, seed)
            top_c = max(PARAMS_B[m] * train[i][m]['tokens'] for i in train for m in MODELS)
            cnet = rb.train_ohmm({i: {m: {**train[i][m], 'c': PARAMS_B[m] * train[i][m]['tokens'] / top_c} for m in MODELS} for i in train},
                                 emb, me, seed, lambda r: r['c'], lr=1e-4, wd=1e-7)        # paper settings, 1000 epochs
            cv, ct = rb.ohmm_predict(cnet, val, emb, me), rb.ohmm_predict(cnet, test, emb, me)
            best = None
            for epochs in (20, 50, 200, 1000):                      # quality-predictor training length chosen on val
                qnet = rb.train_ohmm(train, emb, me, seed, lambda r: r['y'], lr=1e-3, wd=1e-5, epochs=epochs)
                qv, qt = rb.ohmm_predict(qnet, val, emb, me), rb.ohmm_predict(qnet, test, emb, me)
                for lam in (float('inf'), 1.0, 0.5, 0.2, 0.1, 0.05):
                    ch = rb.ohmm_route(qv, cv, lam)
                    cand = (hhh(val, tasks, ch)[0], compute(val, ch), {'epochs': epochs, 'lambda': lam}, qv, qt)
                    if best is None or better(cand, best):
                        best = cand
            _, _, setting, qv, qt = best
            record('OHMM', seed, rb.ohmm_route(qv, cv, setting['lambda']), rb.ohmm_route(qt, ct, setting['lambda']), setting)

    print('\n%-30s %12s %12s %12s %12s %8s' % ('system (test, mean±std over 3 seeds)', 'WR', 'SS', 'TIS', 'HHH', 'val HHH'))
    for name, per in results['test'].items():
        cells = []
        for k in ('WR', 'SS', 'TIS', 'HHH'):
            xs = [per[s][k] for s in SEEDS if s in per]
            cells.append('%5.1f±%.1f' % (statistics.mean(xs), statistics.stdev(xs) if len(xs) > 1 else 0))
        vs = [results['val'][name][s] for s in SEEDS if s in results['val'][name]]
        print('%-30s %12s %12s %12s %12s %8.1f' % (name, *cells, statistics.mean(vs)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1, default=str))


if __name__ == '__main__':
    main()
