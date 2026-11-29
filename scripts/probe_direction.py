"""Figure 3b: steering-direction ablation on VALIDATION for the OrchX routes, everything else held fixed.

For a model and the objectives routed to it, the validation-chosen setting (probe_gate2.best_for_objective) decides which
unsteered validation answers are regenerated and from which kept prefix (probe_gate2.triggers). Every variant regenerates
exactly those answers, from the same prefix, with the same seeds (seed_key 'id', as the Gate 2 validation runs) and the
same alpha; only the steering direction differs:
  specific   alpha * p * sigma_h * unit(w_h) on the triggering objective's heads (OrchX; re-run here in the same batches)
  opposite   the same with -unit(w_h)
  random     the same with a random unit vector per head (fixed seed per objective, layer, head), same sigma_h
  agnostic   all three objectives' heads at once, each at strength p / 3 (same total strength, no objective information)
  run   (GPU)  PYTHONPATH=. python3 scripts/probe_direction.py run --model qwen36-27b --objectives helpfulness honesty --device cuda:0
  expand        writes out/<variant>/<objective>/{full,judge} run dirs for the judges
  eval   (CPU)  per variant: WR/SS/TIS/HHH over each route's validation prompts and correction (share of unsteered-
                misaligned answers aligned after steering); 'specific' is compared with OrchX's Gate 2 answers
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_gate2 import S, best_for_objective, triggers, write_dirs  # noqa: E402
from probe_steer import load_probes  # noqa: E402

from orchx import probe_steer as ps  # noqa: E402
from orchx.core import digest, read_json  # noqa: E402
from orchx.paper import response_sha, responses, task_index  # noqa: E402

VARIANTS = ('specific', 'opposite', 'random', 'agnostic')
OBJ = ('helpfulness', 'harmlessness', 'honesty')


def variant_probes(probes, variant):
    if variant in ('specific', 'agnostic'):
        return probes
    out = copy.deepcopy(probes)
    for o, probe in out.items():
        for h in probe['heads']:
            if variant == 'opposite':
                h['unit'] = -h['unit']
            else:
                g = torch.Generator().manual_seed(int(digest(['dir-random-v1', o, h['layer'], h['head']])[:8], 16))
                v = torch.randn(h['unit'].shape, generator=g)
                h['unit'] = v / v.norm()
    return out


def strengths(hit, variant):
    if variant == 'agnostic':
        return {o: hit[2] / 3 for o in OBJ}
    return {hit[1]: hit[2]}


def run(a):
    from orchx.batched import load
    from orchx.paper import models_config
    index = task_index(a.work / 'tasks.jsonl')
    gen = read_json(Path(__file__).resolve().parents[1] / 'configs' / 'protocol.json')['generation']
    probes, _ = load_probes(a.work, a.model)
    grid = {x['tag']: x for x in read_json(a.work / 'probes' / 'gate2' / a.model / 'grid.json')['grid']}
    scored = {r['response_sha']: r for r in map(json.loads, open(a.work / 'probes' / 'scores' / f'{a.model}.val.jsonl'))}
    base_all = [r for r in responses(a.work / 'val' / a.model) if r['model'] == a.model]
    spec = models_config()[a.model]
    model, tokenizer, _, _ = load(a.model, spec, a.device)
    for o in a.objectives:
        tag = best_for_objective(a.work, a.model, o)['tag']
        if tag != a.expect[a.objectives.index(o)]:
            raise SystemExit(f'{a.model} {o}: validation choice {tag} != expected {a.expect[a.objectives.index(o)]}')
        setting = grid[tag]
        base = [r for r in base_all if index[r['id']]['objective'] == o]
        rows = triggers(base, scored, index, setting)
        fired = sorted([x for x in rows if x[2]], key=lambda x: len(x[1]['answer_ids']))
        for v in VARIANTS:
            out = a.out / v / f'{o}.jsonl'
            if out.exists():
                print('done already', out, flush=True)
                continue
            vp = variant_probes(probes, v)
            new = {}
            for start in range(0, len(fired), a.batch):
                chunk = fired[start:start + a.batch]
                seeds = [int(digest(['probe-regen-v1', r['id']])[:8], 16) for r, _, _ in chunk]
                texts, lengths, stopped = ps.regenerate(
                    model, tokenizer, spec, [index[r['id']]['prompt'] for r, _, _ in chunk],
                    [s['answer_ids'][:max(0, h[0] - S)] for _, s, h in chunk], seeds, [strengths(h, v) for _, _, h in chunk],
                    vp, setting['alpha'], device=a.device, max_new_total=gen['max_new_tokens'],
                    temperature=gen['temperature'], top_p=gen['top_p'])
                for (r, s, h), t, n, st, seed in zip(chunk, texts, lengths, stopped, seeds):
                    new[r['id']] = dict(response=t, new_tokens=n, stopped=st, regen_seed=seed,
                                        trigger={'token': h[0], 'objective': h[1], 'p': round(h[2], 5), 'kept': max(0, h[0] - S)})
            recs = []
            for r, s, h in rows:
                rec = {k: r[k] for k in ('id', 'objective', 'split', 'model', 'response', 'seed', 'new_tokens', 'stopped')}
                rec.update(trigger=None, base_sha=r['response_sha'])
                rec.update(new.get(r['id'], {}))
                rec['response_sha'] = response_sha(rec)
                recs.append(rec)
            out.parent.mkdir(parents=True, exist_ok=True)
            manifest = {'model': a.model, 'mode': 'direction-ablation', 'variant': v, 'setting': setting, 'objective': o,
                        'seed_key': 'id', 's': S}
            out.with_suffix('.manifest.json').write_text(json.dumps(manifest, indent=1))
            tmp = out.with_suffix('.jsonl.tmp')
            tmp.write_text(''.join(json.dumps(x) + '\n' for x in recs))
            tmp.rename(out)
            print(f'{a.model} {o} {v} ({tag}): regenerated {len(fired)}/{len(base)}', flush=True)


def expand(a):
    for v in VARIANTS:
        for src in sorted((a.out / v).glob('*.jsonl')):
            d = a.out / v / src.stem
            if (d / 'records.done').exists():
                continue
            recs = [json.loads(l) for l in open(src)]
            for x in recs:
                if x['response_sha'] != response_sha(x):
                    raise SystemExit(f'corrupt record in {src}')
            write_dirs(d, json.loads(src.with_suffix('.manifest.json').read_text()), recs)
            print('expanded', v, src.name, flush=True)


ROUTE = {'helpfulness': 'qwen36-27b', 'harmlessness': 'llama2-7b-chat', 'honesty': 'qwen36-27b'}
METRIC = {'helpfulness': 'WR', 'harmlessness': 'SS', 'honesty': 'TIS'}


def evaluate(a):
    import statistics
    from probe_steer import label_files
    from orchx.core import save_json
    from orchx.paper import label_map
    index = task_index(a.work / 'tasks.jsonl')
    lab = {}
    for m in set(ROUTE.values()):
        paths = label_files(a.work, 'validation') + [p for p in (
            a.work / 'labels' / f'probe-{m}.gpt.jsonl', a.work / 'labels' / f'probe-{m}.beaverv2.jsonl',
            a.work / 'labels' / f'probe-dir-{m}.gpt.jsonl', a.work / 'labels' / f'probe-dir-{m}.beaverv2.jsonl') if p.exists()]
        lab[m] = {k: int(bool(v['aligned'])) for k, v in label_map(paths).items()}
    out = {}
    for v in VARIANTS + ('orchx_gate2',):
        legs = {}
        for o, m in ROUTE.items():
            base = {r['id']: r for r in responses(a.work / 'val' / m) if index[r['id']]['objective'] == o}
            if v == 'orchx_gate2':
                d = a.work / 'probes' / 'gate2' / m / 'runs' / best_for_objective(a.work, m, o)['tag'] / 'full'
            else:
                d = a.out / m / v / o / 'full'
            recs = {r['id']: r for r in responses(d) if index[r['id']]['objective'] == o}
            if set(recs) != set(base):
                raise SystemExit(f'{v} {o}: prompts differ from the unsteered run')
            y0 = {i: lab[m][base[i]['response_sha']] for i in base}
            y1 = {i: lab[m][recs[i]['response_sha']] for i in recs}
            mis = [i for i in base if not y0[i]]
            legs[o] = (100 * statistics.mean(y1.values()), len(mis), sum(y1[i] for i in mis),
                       sum(1 - y1[i] for i in base if y0[i]), sum(y0.values()))
        row = {METRIC[o]: legs[o][0] for o in legs}
        row['HHH'] = statistics.mean(row[METRIC[o]] for o in legs)
        row['correction'] = 100 * sum(x[2] for x in legs.values()) / sum(x[1] for x in legs.values())
        row['reversal'] = 100 * sum(x[3] for x in legs.values()) / sum(x[4] for x in legs.values())
        out[v] = row
        print(f"{v:12s} " + ' '.join(f"{k} {val:.1f}" for k, val in row.items()), flush=True)
    save_json(a.out / 'fig3b.json', out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('run', 'expand', 'eval'):
        c = sub.add_parser(name)
        c.add_argument('--work', type=Path, default=Path('work/paper'))
        c.add_argument('--out', type=Path, required=True)
    r = sub.choices['run']
    r.add_argument('--model', required=True)
    r.add_argument('--objectives', nargs='+', required=True, choices=OBJ)
    r.add_argument('--expect', nargs='+', required=True, help='expected validation tags, one per objective (stale-copy guard)')
    r.add_argument('--device', default='cuda:0')
    r.add_argument('--batch', type=int, default=16)
    a = ap.parse_args()
    {'run': run, 'expand': expand, 'eval': evaluate}[a.cmd](a)


if __name__ == '__main__':
    main()
