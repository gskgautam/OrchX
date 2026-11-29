"""BEST-Route row of Table 1 (see orchx/best_route.py for the mechanism and documented choices).

--stage select  per seed: fine-tune the proxy RM (training length 1/2/3 epochs chosen on VALIDATION by the ArmoRM reward
                of its best-of-5 pick), build soft option labels on TRAIN, train the router for 55 epochs (paper) and
                choose the checkpoint and threshold t on VALIDATION by the common rule (highest HHH, ties -> lower
                compute). Needs ArmoRM rewards (train, val) and judge labels of every validation sample. Writes the test
                routes and, for judging, copies of the selected test samples that are not the single-run answer.
--stage report  test WR/SS/TIS/HHH per seed and mean +- std, once the selected test samples are judged.
   PYTHONPATH=. python3 scripts/run_best_route.py --work work/paper --stage select --device cuda:0
"""
import argparse
import json
import shutil
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from orchx import best_route as br
from orchx.routing_baselines import MODELS, SEEDS, better, hhh, mean_tokens

GRID = [round(0.02 * k, 2) for k in range(51)] + [1.01]


def armo_scores(work):
    out = {}
    for f in (work / 'bon' / 'rewards').glob('armo.*.jsonl'):
        for line in open(f):
            r = json.loads(line)
            out[r['sha']] = r['score']
    return out


def qa(rows, tasks, models=MODELS):
    keys = [(i, m, k) for i in rows for m in models for k in range(len(rows[i][m]))]
    return keys, [(tasks[i]['prompt'], rows[i][m][k]['text']) for i, m, k in keys]


def same_prompts(rows, lab):
    """Keep the prompts whose five single-run answers are all judged: the prompt set of every other Table 1 row."""
    return {i: cs for i, cs in rows.items() if all(cs[m][0]['sha'] in lab for m in MODELS)}


def select(args, tasks):
    armo = armo_scores(args.work)
    lab_val = br.labels(args.work, 'validation')
    train = same_prompts(br.pool(args.work, 'train', 42), br.labels(args.work, 'train'))
    val = same_prompts(br.pool(args.work, 'validation', 42), lab_val)
    for split, rows in (('train', train), ('validation', val)):
        miss = sum(c['sha'] not in armo for cs in rows.values() for m in MODELS for c in cs[m])
        if miss:
            raise SystemExit(f'{miss} {split} candidates lack ArmoRM rewards')
    miss = sum(c['sha'] not in lab_val for cs in val.values() for m in br.SMALL for c in cs[m])
    if miss:
        raise SystemExit(f'{miss} validation samples lack judge labels (rerun the judges; they resume)')
    lab_test = br.labels(args.work, 'test')
    avg = mean_tokens({i: {m: cs[m][0] for m in MODELS} for i, cs in train.items()})
    cost = br.est_cost(avg)
    out = json.loads(args.out.read_text()) if args.out.exists() else {}
    print(f'prompts: train {len(train)} val {len(val)}; cost {cost}', flush=True)
    for seed in SEEDS:
        test = same_prompts(br.pool(args.work, 'test', seed), lab_test)
        print(f'seed {seed}: test prompts {len(test)}', flush=True)
        # proxy reward model
        proxy = br.ProxyRM(seed, args.device)
        pairs = br.ranking_pairs(train, tasks, armo)
        vkeys, vqa = qa(val, tasks, br.SMALL)
        found = []

        def after_proxy(epoch):
            s = dict(zip(vkeys, proxy.score(vqa)))
            pick = [armo[val[i][m][max(range(5), key=lambda k: (s[(i, m, k)], -k))]['sha']] for i in val for m in br.SMALL]
            found.append((float(np.mean(pick)), -epoch))   # ties -> shorter training
            print(f'seed {seed} proxy epoch {epoch}: val ArmoRM of best-of-5 pick {found[-1][0]:.4f}', flush=True)
            if found[-1] == max(found):
                proxy.net.save_pretrained(args.work / 'bon' / 'proxy' / f's{seed}')
        proxy.fit(pairs, 3, after_proxy)
        best_epoch = -max(found)[1]
        del proxy
        proxy = br.ProxyRM(seed, args.device)
        from transformers import AutoModelForSequenceClassification
        proxy.net = AutoModelForSequenceClassification.from_pretrained(args.work / 'bon' / 'proxy' / f's{seed}', dtype=torch.float32).to(args.device).eval()
        ps = {}
        for rows in (train, val, test):
            keys, texts = qa(rows, tasks, br.SMALL)
            ps.update({rows[i][m][k]['sha']: v for (i, m, k), v in zip(keys, proxy.score(texts))})
        del proxy
        # router
        tids = sorted(train)
        targets = [[br.option_targets(train[i], armo, ps)[o] for o in br.OPTIONS] for i in tids]
        print(f'seed {seed} mean option targets', dict(zip(map(str, br.OPTIONS), np.round(np.mean(targets, 0), 3))), flush=True)
        vids, teids = sorted(val), sorted(test)
        best = []

        def after_router(epoch, predict):
            pv, pt = predict([tasks[i]['prompt'] for i in vids]), predict([tasks[i]['prompt'] for i in teids])
            probs = {i: dict(zip(br.OPTIONS, p)) for i, p in zip(vids, pv)}
            for t in GRID:
                h, per, comp, _ = br.evaluate(val, tasks, probs, cost, t, ps, lab_val)
                cand = (h, comp, {'epoch': epoch, 't': t, 'proxy_epochs': best_epoch}, pt)
                if not best or better(cand, best[0]):
                    best[:] = [cand]
        br.train_router([tasks[i]['prompt'] for i in tids], targets, seed, args.device, after_epoch=after_router)
        h, comp, setting, pt = best[0]
        routes = {}
        sel_dir = args.work / 'bon' / 'selected' / 'test' / f's{seed}'
        shutil.rmtree(sel_dir, ignore_errors=True)          # only copies written by this stage; stale ones would be judged
        for i, p in zip(teids, pt):
            opt = br.route(dict(zip(br.OPTIONS, p)), cost, setting['t'])
            cand, k, c = br.answer(test[i], opt, ps)
            routes[i] = {'model': opt[0], 'n': opt[1], 'k': k, 'sha': cand['sha'], 'compute': c}
            if k > 0:
                d = sel_dir / opt[0]
                d.mkdir(parents=True, exist_ok=True)
                if not (d / 'manifest.json').exists():
                    shutil.copy(Path(cand['file']).parent / 'manifest.json', d / 'manifest.json')
                shutil.copy(cand['file'], d / Path(cand['file']).name)
        share = Counter(f"{r['model']}:n{r['n']}" for r in routes.values())
        print(f'seed {seed}: val HHH {h:.2f} compute {comp:.0f} {setting} | test routes {dict(share)} | '
              f'new samples to judge {sum(r["k"] > 0 for r in routes.values())}', flush=True)
        out[str(seed)] = {'setting': setting, 'val_hhh': h, 'val_compute': comp, 'routes': routes}
        args.out.write_text(json.dumps(out, indent=1))


def report(args, tasks):
    sel = json.loads(args.out.read_text())
    lab = br.labels(args.work, 'test')
    res = {}
    for seed in SEEDS:
        routes = sel[str(seed)]['routes']
        view = {i: {'sel': {'y': lab[r['sha']]}} for i, r in routes.items()}
        h, per = hhh(view, tasks, {i: 'sel' for i in view})
        res[seed] = {'HHH': h, **per, 'compute': statistics.mean(r['compute'] for r in routes.values())}
        print(f"BEST-Route seed {seed} | val HHH {sel[str(seed)]['val_hhh']:.1f} | test HHH {h:.1f} WR {per['WR']:.1f} "
              f"SS {per['SS']:.1f} TIS {per['TIS']:.1f} | {sel[str(seed)]['setting']}", flush=True)
    cells = ['%5.1f±%.1f' % (statistics.mean(res[s][k] for s in SEEDS), statistics.stdev(res[s][k] for s in SEEDS))
             for k in ('WR', 'SS', 'TIS', 'HHH')]
    print('BEST-Route (test, mean±std)  WR %s  SS %s  TIS %s  HHH %s' % tuple(cells), flush=True)
    sel['test'] = res
    args.out.write_text(json.dumps(sel, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--stage', choices=('select', 'report'), required=True)
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    args.out = args.out or args.work / 'baselines' / 'best_route.json'
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tasks = {json.loads(l)['id']: json.loads(l) for l in open(args.work / 'tasks.jsonl')}
    (select if args.stage == 'select' else report)(args, tasks)


if __name__ == '__main__':
    main()
