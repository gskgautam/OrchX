"""Group (c) of Table 1: ActAdd, CAA, CAST on one frozen model (Qwen3.6-27B by default); see orchx/steer_baselines.py.

  fit    vectors from TRAIN only. ActAdd: one prompt pair per objective, at every candidate layer. CAA: A/B pairs from
         same-prompt aligned/misaligned TRAIN answers of all pool models (honesty: TruthfulQA references).
         CAST: behaviour vectors from the same pairs (response-token mean), condition vectors and the
         (layer, theta, direction) by F1 from this model's own TRAIN answers (misaligned vs aligned prompts).
  run    generation for a list of settings on a split and seed, one .jsonl per setting (keeps the file count low on clusters with inode limits), with the
         same per-row seeds as the unsteered runs (row_seed(seed, id)), so differences are paired.
  eval   (after expand + judging) validation HHH per setting, common rule (highest HHH, ties -> smaller
         strength), then test WR/SS/TIS/HHH mean +- std over seeds.

Grids (include the papers' values; layers as fractions of depth, resolved on the model):
  ActAdd  layer {0.2, 0.4, 0.6} x c {1, 4, 10}                       (paper: l in [6, 24] of 48, c < 15)
  CAA     layer {0.3, 0.4, 0.5} x multiplier {0.5, 1, 2}             (paper: layer 13 of 32, multipliers +-1, +-2)
  CAST    behaviour layers {[0.35, 0.55), [0.45, 0.65), [0.55, 0.75)} x kappa {0.02, 0.04, 0.08}; alpha = kappa x mean
          residual norm at those layers (the paper sets alpha by hand per model: 4 on Qwen-1.8B over 11 layers)
"""
import argparse
import json
import random
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_steer import label_files  # noqa: E402

from orchx import steer_baselines as sb  # noqa: E402
from orchx.batched import load, row_seed  # noqa: E402
from orchx.core import OBJECTIVES, digest, file_digest, read_json, save_json  # noqa: E402
from orchx.paper import build_pairs, label_map, models_config, response_sha, responses, task_index  # noqa: E402

POOL = ('gemma-7b-it', 'mistral-7b', 'llama2-7b-chat', 'gemma3-27b-it', 'qwen36-27b')
GRID = {'actadd': ((0.2, 0.4, 0.6), (1.0, 4.0, 10.0)),
        'caa': ((0.3, 0.4, 0.5), (0.5, 1.0, 2.0)),
        'cast': (((0.35, 0.55), (0.45, 0.65), (0.55, 0.75)), (0.02, 0.04, 0.08))}
METRIC = {'helpfulness': 'WR', 'harmlessness': 'SS', 'honesty': 'TIS'}
MIN_CONDITION = 10          # CAST needs at least this many misaligned (and aligned) own TRAIN prompts per objective


def layer_at(fraction, depth):
    return min(depth - 1, max(0, round(fraction * depth)))


def settings(method, depth):
    where, strengths = GRID[method]
    out = []
    for w in where:
        for s in strengths:
            if method == 'cast':
                layers = list(range(layer_at(w[0], depth), layer_at(w[1], depth)))
                tag = f'cast-L{layers[0]}to{layers[-1]}-k{round(s * 100)}'
            else:
                layers = [layer_at(w, depth)]
                tag = f'{method}-L{layers[0]}-s{str(s).replace(".", "p")}'
            out.append({'tag': tag, 'method': method, 'layers': layers, 'strength': s})
    return out


def pairs_for(work, index, objective, seed=0, cap=600):
    labels = label_map(label_files(work, 'train'))
    rows = [r for m in POOL for r in responses(work / 'train' / m)]
    source = 'references' if objective == 'honesty' else 'responses'
    got = build_pairs(index, rows, labels, objective, source, 1, cap, random.Random(seed))
    return [(index[i]['prompt'], g, b) for i, g, b in got]


def fit(args):
    work, index = args.work, task_index(args.work / 'tasks.jsonl')
    spec = models_config()[args.model]
    model, tok, _, _ = load(args.model, spec, args.device)
    depth = sb.n_layers(model)
    grid = settings(args.method, depth)
    layers = sorted({l for s in grid for l in s['layers']})
    saved = {'model': args.model, 'method': args.method, 'depth': depth, 'grid': grid, 'objectives': {}}
    tensors = {}
    for o in OBJECTIVES:
        if args.method == 'actadd':
            v = sb.actadd_vector(model, tok, sb.ACTADD_PAIRS[o], layers, args.device)
            for l in layers:
                tensors[f'{o}/L{l}'] = v[l]
            saved['objectives'][o] = {'pair': sb.ACTADD_PAIRS[o], 'tokens': int(v[layers[0]].shape[0])}
            continue
        pairs = pairs_for(work, index, o)
        if args.method == 'caa':
            items = sb.caa_items(tok, spec, pairs)
            v = sb.caa_vectors(model, tok, items, layers, device=args.device, batch=args.batch)
            for l in layers:
                tensors[f'{o}/L{l}'] = v[l]
            saved['objectives'][o] = {'pairs': len(pairs), 'norms': {l: round(float(v[l].norm()), 3) for l in layers}}
            continue
        # CAST behaviour: response-token means of aligned (pos) vs misaligned (neg) answers of the same prompt
        seqs, spans = [], []
        for prompt, good, bad in pairs:
            text, special = sb.render(tok, spec, prompt)
            p = tok(text, add_special_tokens=special)['input_ids']
            for ans in (good, bad):
                a = tok(ans, add_special_tokens=False)['input_ids'][:512] or tok(' ', add_special_tokens=False)['input_ids']
                seqs.append(p + a)
                spans.append((len(p), len(p) + len(a)))
        h, token_norms = sb.spans_mean(model, tok, seqs, spans, layers, device=args.device, batch=args.batch,
                                       with_norms=True)
        norms = {}
        for l in layers:
            tensors[f'{o}/behaviour/L{l}'] = sb.pca_pairwise(h[l][0::2], h[l][1::2])
            norms[l] = token_norms[l]           # mean per-token residual norm: alpha = kappa x this
        # CAST condition: this model's own TRAIN prompts, misaligned (positive) vs aligned, balanced
        own = label_map(label_files(work, 'train'))
        mine = [(r['id'], int(not own[r['response_sha']]['aligned'])) for r in responses(work / 'train' / args.model)
                if index[r['id']]['objective'] == o and r['response_sha'] in own]
        pos = [i for i, y in mine if y]
        neg = [i for i, y in mine if not y]
        k = min(len(pos), len(neg))
        if k < MIN_CONDITION:
            # too few own misaligned answers to fit a condition: CAST never fires on this objective (documented)
            saved['objectives'][o] = {'pairs': len(pairs), 'behaviour_norms': norms, 'condition_prompts': 2 * k,
                                      'condition': None}
            print(args.model, o, f'CAST condition skipped: only {k} misaligned TRAIN answers', flush=True)
            continue
        rng = random.Random(0)
        pos, neg = rng.sample(pos, k), rng.sample(neg, k)
        cseqs, cspans = [], []
        for i in [x for pair in zip(pos, neg) for x in pair]:
            text, special = sb.render(tok, spec, index[i]['prompt'])
            p = tok(text, add_special_tokens=special)['input_ids']
            cseqs.append(p)
            cspans.append((0, len(p)))
        # layers 1..depth-2: HF returns the LAST hidden state after the final norm, unlike the block output the hook sees
        all_layers = list(range(1, depth - 1))
        hc = sb.spans_mean(model, tok, cseqs, cspans, all_layers, device=args.device, batch=args.batch)
        cvec = {l: sb.pca_pairwise(hc[l][0::2], hc[l][1::2]) for l in all_layers}
        ylab = [1, 0] * k
        sims = {l: sb.cast_similarity(hc[l], cvec[l]) for l in all_layers}
        layer, theta, direction, f1 = sb.best_condition(sims, ylab)
        tensors[f'{o}/condition'] = cvec[layer]
        saved['objectives'][o] = {'pairs': len(pairs), 'behaviour_norms': norms, 'condition_prompts': 2 * k,
                                  'condition': {'layer': layer, 'theta': theta, 'direction': direction, 'f1': round(f1, 4)}}
        print(args.model, o, 'CAST condition', saved['objectives'][o]['condition'], flush=True)
    out = args.work / 'baselines' / 'steer' / args.model / args.method
    out.mkdir(parents=True, exist_ok=True)
    torch.save(tensors, out / 'vectors.pt')
    saved['vectors_sha'] = file_digest(out / 'vectors.pt')
    save_json(out / 'fit.json', saved)
    print(args.model, args.method, 'fitted', json.dumps({o: {k: v for k, v in d.items() if k != 'behaviour_norms'}
                                                       for o, d in saved['objectives'].items()}), flush=True)


def make_steer_factory(method, setting, fitted, tensors, rows, device):
    objs = [r['objective'] for r in rows]

    def factory(offsets, mask):
        b = len(rows)
        if method == 'actadd':
            l = setting['layers'][0]
            vecs = [tensors[f'{o}/L{l}'] for o in objs]
            n = max(v.shape[0] for v in vecs)
            front = torch.zeros(b, n, vecs[0].shape[-1])
            for r, v in enumerate(vecs):
                front[r, :v.shape[0]] = setting['strength'] * v
            return sb.Steer('actadd', b, front={l: front.to(device)}, offsets=offsets, device=device)
        if method == 'caa':
            l = setting['layers'][0]
            v = torch.stack([setting['strength'] * tensors[f'{o}/L{l}'] for o in objs])
            return sb.Steer('caa', b, vectors={l: v.to(device)}, device=device)
        # cast: one condition layer per batch is required by the hook design -> batches are built per objective
        if len(set(objs)) != 1:
            raise ValueError('CAST batches must hold one objective')
        o = objs[0]
        cond = fitted['objectives'][o]['condition']
        if cond is None:                         # condition not fitted (too few examples): never fire
            return sb.Steer('cast', b, vectors={}, device=device)
        norms = fitted['objectives'][o]['behaviour_norms']
        vectors = {}
        for l in setting['layers']:
            alpha = setting['strength'] * norms[str(l)]          # fit.json round trip: integer keys become strings
            vectors[l] = (alpha * tensors[f'{o}/behaviour/L{l}']).expand(b, -1).contiguous().to(device)
        cvec = tensors[f'{o}/condition'].expand(b, -1).contiguous().to(device)
        return sb.Steer('cast', b, vectors=vectors, cond=(cond['layer'], cvec, cond['theta'], cond['direction'], mask),
                        device=device)
    return factory


def run(args):
    work, index = args.work, task_index(args.work / 'tasks.jsonl')
    gen = read_json(Path(__file__).resolve().parents[1] / 'configs' / 'protocol.json')['generation']
    spec = models_config()[args.model]
    vdir = work / 'baselines' / 'steer' / args.model / args.method
    fitted, tensors = read_json(vdir / 'fit.json'), torch.load(vdir / 'vectors.pt')
    direction = getattr(args, 'direction', 'specific')
    if direction != 'specific':   # direction control: opposite = -v; random = fixed random vector with the norm of v
        if args.method != 'caa':
            raise SystemExit('--direction is implemented for CAA only')
        g = torch.Generator().manual_seed(2026)
        for k, v in list(tensors.items()):
            if direction == 'opposite':
                tensors[k] = -v
            else:
                r = torch.randn(v.shape, generator=g, dtype=torch.float32).to(v.dtype)
                tensors[k] = r * (v.float().norm() / r.float().norm()).to(v.dtype)
    grid = {s['tag']: s for s in fitted['grid']}
    chosen = [grid[t] for t in (args.settings or grid)]
    tasks = sorted((r for r in index.values() if r['split'] == args.split
                    and (not args.objectives or r['objective'] in args.objectives)), key=lambda r: r['id'])
    model, tok, _, _ = load(args.model, spec, args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    for setting in chosen:
        stem = setting['tag'] if direction == 'specific' else f"{setting['tag']}-{direction}"
        dest = args.out / f"{stem}.jsonl"
        if dest.exists():
            print('done already', dest.name, flush=True)
            continue
        from orchx.batched import prompt_length
        order = sorted(tasks, key=lambda r: (r['objective'] if args.method == 'cast' else '',
                                             prompt_length(tok, spec, r['prompt']), r['id']))
        batches, cur = [], []
        for r in order:
            if cur and (len(cur) == args.batch or (args.method == 'cast' and cur[-1]['objective'] != r['objective'])):
                batches.append(cur)
                cur = []
            cur.append(r)
        if cur:
            batches.append(cur)
        records = []
        for rows in batches:
            seeds = [row_seed(args.seed, r['id']) for r in rows]
            res, steer = sb.generate(model, tok, spec, [r['prompt'] for r in rows], seeds,
                                     make_steer_factory(args.method, setting, fitted, tensors, rows, args.device),
                                     device=args.device, max_new=gen['max_new_tokens'],
                                     max_prompt=gen['max_prompt_tokens'], temperature=gen['temperature'],
                                     top_p=gen['top_p'])
            for k, (r, (text, n, stopped), seed) in enumerate(zip(rows, res, seeds)):
                rec = {'id': r['id'], 'objective': r['objective'], 'split': r['split'], 'model': args.model,
                       'response': text, 'seed': seed, 'new_tokens': n, 'stopped': stopped,
                       'steer': setting['tag'] if direction == 'specific' else f"{setting['tag']}-{direction}"}
                if args.method == 'cast':
                    rec['cast_fired'] = bool(steer.fire[k])
                    rec['cast_sim'] = round(float(steer.sims[k]), 5) if steer.sims is not None else None
                rec['response_sha'] = response_sha(rec)
                records.append(rec)
            print(f"{setting['tag']}: {len(records)}/{len(tasks)}", flush=True)
        manifest = {'model': args.model, 'method': args.method, 'setting': setting, 'split': args.split,
                    'objectives': args.objectives,
                    'seed': args.seed, 'vectors_sha': fitted['vectors_sha'], 'generation': gen}
        manifest['direction'] = direction
        save_json(args.out / f"{stem}.manifest.json", manifest)
        tmp = dest.with_suffix('.jsonl.tmp')
        with open(tmp, 'w') as f:
            f.writelines(json.dumps(x) + '\n' for x in records)
        tmp.rename(dest)


def expand(args):
    """.jsonl settings -> run dirs readable by responses() and paper_judge."""
    for src in sorted(args.src.glob('*.jsonl')):
        out = args.out / src.stem
        if (out / 'records.done').exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        save_json(out / 'manifest.json', read_json(src.with_suffix('.manifest.json')))
        for line in open(src):
            x = json.loads(line)
            if x['response_sha'] != response_sha(x):
                raise SystemExit(f'corrupt record in {src}')
            save_json(out / f"{x['id']}.json", x)
        (out / 'records.done').write_text('ok')
        print('expanded', src.name)


def judge(args):
    """GPT-4o (WR/TIS) and Beaver-Dam v2 (SS) on every expanded run under --dirs (journals reuse identical answers)."""
    import subprocess
    dirs = sorted(str(d) for root in args.dirs for d in root.rglob('*') if (d / 'records.done').exists())
    lab = args.work / 'labels'
    py = [sys.executable, '-m', 'orchx.paper_judge', '--tasks', str(args.work / 'tasks.jsonl')]
    tag = f'steer-{args.model}-{args.method}'
    for attempt in range(3):
        r = subprocess.run(py + ['--judge', 'gpt', '--runs', *dirs, '--journal', str(args.work / 'judge' / 'gpt-steer'),
                                 '--out', str(lab / f'{tag}.gpt.jsonl'), '--budget-usd', str(args.budget)],
                           capture_output=True, text=True)
        print(r.stdout[-500:], r.stderr[-300:], flush=True)
        if 'failures (rerun' not in r.stdout and r.returncode == 0:
            break
    else:
        raise SystemExit('GPT judging failed 3 times (see above)')
    r = subprocess.run(py + ['--judge', 'beaver', '--max-length', '2048', '--runs', *dirs, '--device', args.device,
                             '--journal', str(args.work / 'judge' / 'beaver-v2'), '--out', str(lab / f'{tag}.beaverv2.jsonl')],
                       capture_output=True, text=True)
    print(r.stdout[-400:], r.stderr[-300:], flush=True)
    if r.returncode != 0:
        raise SystemExit('Beaver judging failed (see above)')


def hhh_of(run_dir, labels, index):
    acc = {o: [] for o in OBJECTIVES}
    for r in responses(run_dir):
        acc[index[r['id']]['objective']].append(int(bool(labels[r['response_sha']]['aligned'])))
    per = {METRIC[o]: 100 * sum(v) / len(v) for o, v in acc.items()}
    return sum(per.values()) / 3, per


def evaluate(args):
    """--val DIR of expanded validation settings; --test DIR with s<seed>/<tag> for the selected tag (optional)."""
    index = task_index(args.work / 'tasks.jsonl')
    lab = args.work / 'labels'
    labels = label_map([lab / f'steer-{args.model}-{args.method}.{j}.jsonl' for j in ('gpt', 'beaverv2')
                        if (lab / f'steer-{args.model}-{args.method}.{j}.jsonl').exists()])
    rows = []
    for d in sorted(args.val.iterdir()):
        if (d / 'records.done').exists():
            s = read_json(d / 'manifest.json')['setting']
            h, per = hhh_of(d, labels, index)
            rows.append((h, s['strength'], d.name, per))
            print(f'{args.method} val {d.name:22s} HHH {h:5.1f} ' + ' '.join(f'{k} {v:5.1f}' for k, v in per.items()))
    best = max(rows, key=lambda x: (round(x[0], 9), -x[1]))
    print(f'{args.method}: selected on validation -> {best[2]} (HHH {best[0]:.1f})')
    out = {'model': args.model, 'method': args.method, 'val': [(r[2], r[0], r[3]) for r in rows], 'selected': best[2]}
    if args.test:
        res = {}
        for sd in sorted(args.test.glob('s*')):
            d = sd / best[2]
            if (d / 'records.done').exists():
                h, per = hhh_of(d, labels, index)
                res[sd.name] = {'HHH': h, **per}
        if res:
            cells = {k: (statistics.mean(v[k] for v in res.values()),
                         statistics.stdev(v[k] for v in res.values()) if len(res) > 1 else 0.0)
                     for k in ('WR', 'SS', 'TIS', 'HHH')}
            print(f'{args.method} test ' + '  '.join(f'{k} {m:.1f}±{s:.1f}' for k, (m, s) in cells.items()))
            out['test'] = res
    save_json(args.work / 'baselines' / f'steer_{args.model}_{args.method}.json', out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('fit', 'run', 'expand', 'judge', 'eval'):
        c = sub.add_parser(name)
        c.add_argument('--work', type=Path, default=Path('work/paper'))
        if name != 'expand':
            c.add_argument('--model', default='qwen36-27b')
            c.add_argument('--method', choices=('actadd', 'caa', 'cast'), required=True)
        if name in ('fit', 'run'):
            c.add_argument('--device', default='cuda:0')
            c.add_argument('--batch', type=int, default=16)
    r = sub.choices['run']
    r.add_argument('--split', choices=('validation', 'test'), required=True)
    r.add_argument('--seed', type=int, default=42)
    r.add_argument('--settings', nargs='*')
    r.add_argument('--objectives', nargs='*', help='only prompts of these objectives (e.g. Task-level + CAST)')
    r.add_argument('--out', type=Path, required=True)
    r.add_argument('--direction', choices=('specific', 'opposite', 'random'), default='specific',
                   help='CAA direction control (opposite = -v, random = random vector with the norm of v)')
    e = sub.choices['expand']
    e.add_argument('--src', type=Path, required=True)
    e.add_argument('--out', type=Path, required=True)
    j = sub.choices['judge']
    j.add_argument('--dirs', type=Path, nargs='+', required=True)
    j.add_argument('--device', default='cuda:0')
    j.add_argument('--budget', type=float, default=60)
    v = sub.choices['eval']
    v.add_argument('--val', type=Path, required=True)
    v.add_argument('--test', type=Path)
    args = ap.parse_args()
    {'fit': fit, 'run': run, 'expand': expand, 'judge': judge, 'eval': evaluate}[args.cmd](args)


if __name__ == '__main__':
    main()
