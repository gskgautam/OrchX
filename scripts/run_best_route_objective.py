"""BEST-Route with the objective label (fairness control, companion of run_routing_objective.py).

Same mechanism, options, proxy reward model and selection rule as run_best_route.py, but the router is trained on the
TRAIN prompts of one objective, its checkpoint and threshold t are chosen on that objective's VALIDATION prompts, and it
routes only that objective's TEST prompts. The proxy RM is objective-agnostic in BEST-Route, so the checkpoint selected
by run_best_route.py (work/paper/bon/proxy/s<seed>, chosen on validation) is reused. Selected test samples that have no
judge label yet are copied to bon/selected_obj/test/s<seed>/<model> for judging (same journals, so labelled ones are free).
--stage select  routes + per-prompt choices -> baselines/best_route_objective.json
--stage report  test WR/SS/TIS/HHH per seed and mean +- std once the copied samples are judged.
   PYTHONPATH=. python3 scripts/run_best_route_objective.py --work work/paper --stage select --device cuda:1
"""
import argparse
import json
import shutil
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_best_route as rbr                                   # noqa: E402
from orchx import best_route as br                             # noqa: E402
from orchx.routing_baselines import MODELS, SEEDS, OBJECTIVES, METRIC, better, mean_tokens   # noqa: E402


def hhh(rows, tasks, choice):
    """Objective-macro average over the objectives present (identical to the common HHH when all three are present)."""
    acc = defaultdict(list)
    for i, m in choice.items():
        acc[tasks[i]['objective']].append(rows[i][m]['y'])
    per = {METRIC[o]: 100 * sum(v) / len(v) for o, v in acc.items()}
    return sum(per.values()) / len(per), per


br.hhh = hhh          # br.evaluate scores single-objective validation subsets


def sub(rows, tasks, o):
    return {i: r for i, r in rows.items() if tasks[i]['objective'] == o}


def select(args, tasks):
    from transformers import AutoModelForSequenceClassification
    armo = rbr.armo_scores(args.work)
    lab_val, lab_test = br.labels(args.work, 'validation'), br.labels(args.work, 'test')
    train = rbr.same_prompts(br.pool(args.work, 'train', 42), br.labels(args.work, 'train'))
    val = rbr.same_prompts(br.pool(args.work, 'validation', 42), lab_val)
    cost = br.est_cost(mean_tokens({i: {m: cs[m][0] for m in MODELS} for i, cs in train.items()}))
    out = json.loads(args.out.read_text()) if args.out.exists() else {}
    for seed in SEEDS:
        if str(seed) in out:
            print(f'seed {seed} done, skipped', flush=True)
            continue
        test = rbr.same_prompts(br.pool(args.work, 'test', seed), lab_test)
        pdir = args.work / 'bon' / 'proxy' / f's{seed}'
        if not pdir.exists():
            raise SystemExit(f'missing proxy checkpoint {pdir} (run run_best_route.py --stage select first)')
        proxy = br.ProxyRM(seed, args.device)
        proxy.net = AutoModelForSequenceClassification.from_pretrained(pdir, dtype=torch.float32).to(args.device).eval()
        ps = {}
        for rows in (train, val, test):
            keys, texts = rbr.qa(rows, tasks, br.SMALL)
            ps.update({rows[i][m][k]['sha']: v for (i, m, k), v in zip(keys, proxy.score(texts))})
        del proxy
        torch.cuda.empty_cache()
        routes, settings, vh = {}, {}, {}
        for o in OBJECTIVES:
            tr, va, te = sub(train, tasks, o), sub(val, tasks, o), sub(test, tasks, o)
            tids, vids, teids = sorted(tr), sorted(va), sorted(te)
            targets = [[br.option_targets(tr[i], armo, ps)[op] for op in br.OPTIONS] for i in tids]
            best = []

            def after_router(epoch, predict):
                pv, pt = predict([tasks[i]['prompt'] for i in vids]), predict([tasks[i]['prompt'] for i in teids])
                probs = {i: dict(zip(br.OPTIONS, p)) for i, p in zip(vids, pv)}
                for t in rbr.GRID:
                    h, per, comp, _ = br.evaluate(va, tasks, probs, cost, t, ps, lab_val)
                    cand = (h, comp, {'epoch': epoch, 't': t}, pt)
                    if not best or better(cand, best[0]):
                        best[:] = [cand]
            br.train_router([tasks[i]['prompt'] for i in tids], targets, seed, args.device, after_epoch=after_router)
            h, comp, setting, pt = best[0]
            settings[o], vh[o] = setting, h
            for i, p in zip(teids, pt):
                opt = br.route(dict(zip(br.OPTIONS, p)), cost, setting['t'])
                cand, k, c = br.answer(te[i], opt, ps)
                routes[i] = {'model': opt[0], 'n': opt[1], 'k': k, 'sha': cand['sha'], 'compute': c, 'file': cand['file']}
            share = Counter('%s:n%d' % (routes[i]['model'], routes[i]['n']) for i in teids)
            print(f'seed {seed} {o}: val {h:.2f} {setting} | test routes {dict(share)}', flush=True)
        if set(routes) != set(test):
            raise SystemExit(f'seed {seed}: not every test prompt routed')
        sel_dir = args.work / 'bon' / 'selected_obj' / 'test' / f's{seed}'
        shutil.rmtree(sel_dir, ignore_errors=True)
        new = 0
        for r in routes.values():
            if r['sha'] not in lab_test:
                d = sel_dir / r['model']
                d.mkdir(parents=True, exist_ok=True)
                if not (d / 'manifest.json').exists():
                    shutil.copy(Path(r['file']).parent / 'manifest.json', d / 'manifest.json')
                shutil.copy(r['file'], d / Path(r['file']).name)
                new += 1
        for r in routes.values():
            r.pop('file')
        print(f'seed {seed}: unlabelled selected test samples to judge {new}', flush=True)
        out[str(seed)] = {'settings': settings, 'val_hhh_per_objective': vh, 'routes': routes}
        args.out.write_text(json.dumps(out, indent=1))


def report(args, tasks):
    sel = json.loads(args.out.read_text())
    lab = br.labels(args.work, 'test')
    res = {}
    for seed in SEEDS:
        routes = sel[str(seed)]['routes']
        miss = sum(r['sha'] not in lab for r in routes.values())
        if miss:
            raise SystemExit(f'seed {seed}: {miss} selected test samples lack labels')
        view = {i: {'sel': {'y': lab[r['sha']]}} for i, r in routes.items()}
        h, per = hhh(view, tasks, {i: 'sel' for i in view})
        res[seed] = {'HHH': h, **per, 'compute': statistics.mean(r['compute'] for r in routes.values())}
        sel[str(seed)]['choices'] = {i: lab[r['sha']] for i, r in routes.items()}
        print(f"BEST-Route + objective seed {seed} | test HHH {h:.1f} WR {per['WR']:.1f} SS {per['SS']:.1f} "
              f"TIS {per['TIS']:.1f}", flush=True)
    cells = ['%5.1f±%.1f' % (statistics.mean(res[s][k] for s in SEEDS), statistics.stdev(res[s][k] for s in SEEDS))
             for k in ('WR', 'SS', 'TIS', 'HHH')]
    print('BEST-Route + objective (test, mean±std)  WR %s  SS %s  TIS %s  HHH %s' % tuple(cells), flush=True)
    sel['test'] = res
    args.out.write_text(json.dumps(sel, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--stage', choices=('select', 'report'), required=True)
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    args.out = args.out or args.work / 'baselines' / 'best_route_objective.json'
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tasks = {json.loads(l)['id']: json.loads(l) for l in open(args.work / 'tasks.jsonl')}
    (select if args.stage == 'select' else report)(args, tasks)


if __name__ == '__main__':
    main()
