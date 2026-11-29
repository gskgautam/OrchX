"""BEST-Route + CAST (standard routing, then CAST), on TEST, seeds 42/123/2025.

BEST-Route is the learned router with the highest validation HHH (87.83, mean of three seeds). Its routing decisions
(model, n) are kept exactly as selected on validation (work/paper/baselines/best_route.json). Every one of the n
samples is regenerated WITH CAST on the routed model, at that model's validation-selected CAST setting
(work/paper/baselines/steer_<model>_cast.json), with the SAME sampling seeds as BEST-Route's samples: sample 0 uses
row_seed(seed, id) (the single-run seed), sample k >= 1 uses row_seed(seed * 100 + k, id). BEST-Route's own proxy
reward model of that seed (work/paper/bon/proxy/s<seed>) then picks the best of the n, as in BEST-Route. Compute
counts all n samples. Qwen prompts are always n = 1 with row_seed(seed, id), so they reuse CAST's own Qwen test
answers (steer_baselines run --split test), which have exactly those seeds.

  gen    per 7B model and seed: CAST samples k = 0..n-1 for the prompts BEST-Route sends to that model -> .jsonl
  pick   per seed: proxy-best of the n CAST samples (7B) or CAST's Qwen answer -> system.jsonl (one answer per prompt)
         + per-model run dirs of the chosen answers (for the judges)
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from steer_baselines import make_steer_factory  # noqa: E402

from orchx import best_route as br  # noqa: E402
from orchx import steer_baselines as sb  # noqa: E402
from orchx.batched import load, prompt_length, row_seed  # noqa: E402
from orchx.core import read_json, save_json  # noqa: E402
from orchx.paper import models_config, response_sha, responses, task_index  # noqa: E402
from orchx.routing_baselines import PARAMS_B  # noqa: E402


def cast_setting(work, model):
    sel = read_json(work / 'baselines' / f'steer_{model}_cast.json')['selected']
    vdir = work / 'baselines' / 'steer' / model / 'cast'
    fitted = read_json(vdir / 'fit.json')
    return next(s for s in fitted['grid'] if s['tag'] == sel), fitted, torch.load(vdir / 'vectors.pt')


def sample_seed(seed, k, task_id):
    return row_seed(seed if k == 0 else br.gen_seed(seed, k), task_id)


def gen(args):
    work, index = args.work, task_index(args.work / 'tasks.jsonl')
    routes = read_json(work / 'baselines' / 'best_route.json')[str(args.seed)]['routes']
    wanted = [(i, k) for i, r in sorted(routes.items()) if r['model'] == args.model for k in range(r['n'])]
    setting, fitted, tensors = cast_setting(work, args.model)
    out = work / 'baselines' / 'bestroute_cast' / f's{args.seed}' / f'{args.model}.samples.jsonl'
    if out.exists():
        print('done already', out)
        return
    gen_cfg = read_json(Path(__file__).resolve().parents[1] / 'configs' / 'protocol.json')['generation']
    spec = models_config()[args.model]
    model, tok, _, _ = load(args.model, spec, args.device)
    rows = sorted(wanted, key=lambda x: (index[x[0]]['objective'], prompt_length(tok, spec, index[x[0]]['prompt']), x))
    batches, cur = [], []
    for item in rows:          # CAST batches hold one objective (one condition vector per batch)
        if cur and (len(cur) == args.batch or index[cur[-1][0]]['objective'] != index[item[0]]['objective']):
            batches.append(cur)
            cur = []
        cur.append(item)
    if cur:
        batches.append(cur)
    records = []
    for b in batches:
        tasks = [index[i] for i, _ in b]
        seeds = [sample_seed(args.seed, k, i) for i, k in b]
        res, steer = sb.generate(model, tok, spec, [t['prompt'] for t in tasks], seeds,
                                 make_steer_factory('cast', setting, fitted, tensors, tasks, args.device),
                                 device=args.device, max_new=gen_cfg['max_new_tokens'],
                                 max_prompt=gen_cfg['max_prompt_tokens'], temperature=gen_cfg['temperature'],
                                 top_p=gen_cfg['top_p'])
        for j, ((i, k), (text, n, stopped), s) in enumerate(zip(b, res, seeds)):
            rec = {'id': i, 'k': k, 'objective': index[i]['objective'], 'split': 'test', 'model': args.model,
                   'response': text, 'seed': s, 'new_tokens': n, 'stopped': stopped, 'steer': setting['tag'],
                   'cast_fired': bool(steer.fire[j])}
            rec['response_sha'] = response_sha(rec)
            records.append(rec)
        print(f'{args.model} s{args.seed}: {len(records)}/{len(rows)} samples', flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.jsonl.tmp')
    with open(tmp, 'w') as f:
        f.writelines(json.dumps(r) + '\n' for r in records)
    tmp.rename(out)


def pick(args):
    work, index = args.work, task_index(args.work / 'tasks.jsonl')
    routes = read_json(work / 'baselines' / 'best_route.json')[str(args.seed)]['routes']
    d = work / 'baselines' / 'bestroute_cast' / f's{args.seed}'
    samples = {}
    for m in {r['model'] for r in routes.values()} - {'qwen36-27b'}:
        for line in open(d / f'{m}.samples.jsonl'):
            r = json.loads(line)
            samples[(r['id'], r['k'])] = r
    qwen_dir = Path(str(args.qwen_cast).format(seed=args.seed))
    qwen = {r['id']: r for r in responses(qwen_dir)}
    proxy = br.ProxyRM(args.seed, args.device)
    from transformers import AutoModelForSequenceClassification
    proxy.net = AutoModelForSequenceClassification.from_pretrained(work / 'bon' / 'proxy' / f's{args.seed}',
                                                                   dtype=torch.float32).to(args.device).eval()
    chosen = {}
    multi = [(i, r) for i, r in routes.items() if r['model'] != 'qwen36-27b' and r['n'] > 1]
    qa, keys = [], []
    for i, r in multi:
        for k in range(r['n']):
            keys.append((i, k))
            qa.append((index[i]['prompt'], samples[(i, k)]['response']))
    score = dict(zip(keys, proxy.score(qa))) if qa else {}
    for i, r in routes.items():
        if r['model'] == 'qwen36-27b':
            if r['n'] != 1:
                raise SystemExit('BEST-Route sent a Qwen prompt with n > 1; the Qwen CAST run has one sample')
            rec, comp = qwen[i], PARAMS_B['qwen36-27b'] * qwen[i]['new_tokens']
        else:
            cands = [samples[(i, k)] for k in range(r['n'])]
            best = 0 if r['n'] == 1 else max(range(r['n']), key=lambda k: (score[(i, k)], -k))
            rec, comp = cands[best], PARAMS_B[r['model']] * sum(c['new_tokens'] for c in cands)
        chosen[i] = dict(rec, compute=comp)
    if set(chosen) != {i for i, t in index.items() if t['split'] == 'test'}:
        raise SystemExit('BEST-Route + CAST does not cover every test prompt')
    with open(d / 'system.jsonl', 'w') as f:
        f.writelines(json.dumps(chosen[i]) + '\n' for i in sorted(chosen))
    for m in {r['model'] for r in chosen.values()}:         # per-model run dirs for paper_judge
        md = d / 'judge' / m
        md.mkdir(parents=True, exist_ok=True)
        save_json(md / 'manifest.json', {'model': m, 'system': 'bestroute+cast', 'seed': args.seed})
        for r in chosen.values():
            if r['model'] == m:
                save_json(md / f"{r['id']}.json", {k: v for k, v in r.items() if k != 'compute'})
    print(f's{args.seed}: picked {len(chosen)} answers', flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('gen', 'pick'):
        c = sub.add_parser(name)
        c.add_argument('--work', type=Path, default=Path('work/paper'))
        c.add_argument('--seed', type=int, required=True)
        c.add_argument('--device', default='cuda:0')
    sub.choices['gen'].add_argument('--model', required=True)
    sub.choices['gen'].add_argument('--batch', type=int, default=16)
    sub.choices['pick'].add_argument('--qwen-cast', required=True, help='expanded CAST Qwen test run dir with {seed}')
    args = ap.parse_args()
    {'gen': gen, 'pick': pick}[args.cmd](args)


if __name__ == '__main__':
    main()
