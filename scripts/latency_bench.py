"""Table E latency: measured wall-clock seconds per prompt on ONE GPU type (run every system on the same H200).

Prompts: 96 TEST prompts, 32 per objective, chosen with a fixed seed; batch 32; same decoding as every run.
Modes (per model):
  base           generation only (single model; a task-level route = the routed models' base times per objective)
  probe <tag>    OrchX's steering as implemented: generation, one teacher-forced scoring pass (probe scores), and
                 regeneration of the triggered answers from their kept prefix with the push; all three timed
  steer <method> <tag>   a group (c) method's steered generation (ActAdd / CAA / CAST)
torch.cuda.synchronize() brackets every timed stage; the first batch is a warm-up and is not timed.
   PYTHONPATH=. python3 scripts/latency_bench.py --model qwen36-27b --mode probe --tag all-r50-a10 --out ...
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_gate2 import S, triggers  # noqa: E402
from probe_steer import load_probes  # noqa: E402
from steer_baselines import make_steer_factory  # noqa: E402

from orchx import probe_steer as ps  # noqa: E402
from orchx import steer_baselines as sb  # noqa: E402
from orchx.batched import generate, load, row_seed  # noqa: E402
from orchx.core import read_json, save_json  # noqa: E402
from orchx.paper import models_config, response_sha, task_index  # noqa: E402

OBJ = ('helpfulness', 'harmlessness', 'honesty')


def prompts_for_bench(index, per=32, seed=0):
    rng = random.Random(seed)
    out = []
    for o in OBJ:
        ids = sorted(i for i, t in index.items() if t['split'] == 'test' and t['objective'] == o)
        out += rng.sample(ids, per)
    return out


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    res = fn()
    torch.cuda.synchronize()
    return res, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, default=Path('work/paper'))
    ap.add_argument('--model', required=True)
    ap.add_argument('--mode', choices=('base', 'probe', 'steer'), required=True)
    ap.add_argument('--tag', help='probe: Gate 2 setting tag; steer: group (c) setting tag')
    ap.add_argument('--method', choices=('actadd', 'caa', 'cast'))
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--objective', help='time only this objective\'s prompts (per-objective settings)')
    ap.add_argument('--per', type=int, default=32, help='test prompts per objective (fixed seed)')
    ap.add_argument('--seed', type=int, default=42, help='sampling seed of the timed generations (42, 123 or 2025)')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    index = task_index(a.work / 'tasks.jsonl')
    gen = read_json(Path(__file__).resolve().parents[1] / 'configs' / 'protocol.json')['generation']
    spec = models_config()[a.model]
    model, tok, layers, _ = load(a.model, spec, a.device)
    ids = [i for i in prompts_for_bench(index, per=a.per) if not a.objective or index[i]['objective'] == a.objective]
    kw = dict(device=a.device, max_new=gen['max_new_tokens'], max_prompt=gen['max_prompt_tokens'],
              temperature=gen['temperature'], top_p=gen['top_p'])
    batches = [ids[k:k + a.batch] for k in range(0, len(ids), a.batch)]
    if a.mode == 'steer' and a.method == 'cast':      # CAST batches hold one objective
        batches = [b for b in ([i for i in ids if index[i]['objective'] == o][k:k + a.batch]
                               for o in OBJ for k in range(0, a.per, a.batch)) if b]
    seed = a.seed
    stage = {'generate': 0.0, 'score': 0.0, 'regenerate': 0.0}
    probes = setting = None
    if a.mode == 'probe':
        probes, lead = load_probes(a.work, a.model)
        setting = next(x for x in read_json(a.work / 'probes' / 'gate2' / a.model / 'grid.json')['grid'] if x['tag'] == a.tag)
    if a.mode == 'steer':
        vdir = a.work / 'baselines' / 'steer' / a.model / a.method
        fitted, tensors = read_json(vdir / 'fit.json'), torch.load(vdir / 'vectors.pt')
        st_setting = next(s for s in fitted['grid'] if s['tag'] == a.tag)
    # warm-up (not timed): every code path that is timed below runs once first, so one-off kernel compilation and
    # autotuning (e.g. flash-linear-attention in the teacher-forced scoring pass) is not counted as latency
    wb = batches[0][:4]
    wp, ws = [index[i]['prompt'] for i in wb], [1, 2, 3, 4]
    if a.mode == 'steer':
        sb.generate(model, tok, spec, wp, ws, make_steer_factory(a.method, st_setting, fitted, tensors,
                                                                 [index[i] for i in wb], a.device), **dict(kw, max_new=32))
    else:
        wo = generate(model, tok, layers, spec, wp, ws, **dict(kw, max_new=32))
        if a.mode == 'probe':
            wsc = ps.token_scores(model, tok, spec, wp, [o['response'] for o in wo], probes, device=a.device,
                                  batch=a.batch, lead=lead)
            o0 = index[wb[0]]['objective']
            ps.regenerate(model, tok, spec, wp, [s['answer_ids'][:5] for s in wsc], ws, [{o0: 1.0}] * len(wb), probes,
                          setting['alpha'], device=a.device, max_new_total=32, temperature=gen['temperature'],
                          top_p=gen['top_p'])
    torch.cuda.synchronize()
    fired_total = 0
    for b in batches:
        prompts = [index[i]['prompt'] for i in b]
        seeds = [row_seed(seed, i) for i in b]
        if a.mode == 'steer':
            tasks = [index[i] for i in b]
            _, t = timed(lambda: sb.generate(model, tok, spec, prompts, seeds,
                                             make_steer_factory(a.method, st_setting, fitted, tensors, tasks, a.device), **kw))
            stage['generate'] += t
            continue
        outs, t = timed(lambda: generate(model, tok, layers, spec, prompts, seeds, **kw))
        stage['generate'] += t
        if a.mode == 'base':
            continue
        sc, t = timed(lambda: ps.token_scores(model, tok, spec, prompts, [o['response'] for o in outs], probes,
                                              device=a.device, batch=a.batch, lead=lead))
        stage['score'] += t
        base = []
        for i, o in zip(b, outs):
            r = {'id': i, 'model': a.model, 'response': o['response']}
            r['response_sha'] = response_sha(r)
            base.append(r)
        scored = {r['response_sha']: s for r, s in zip(base, sc)}
        hits = [(r, s, h) for r, s, h in triggers(base, scored, index, setting) if h]
        fired_total += len(hits)
        if hits:
            _, t = timed(lambda: ps.regenerate(
                model, tok, spec, [index[r['id']]['prompt'] for r, _, _ in hits],
                [s['answer_ids'][:max(0, h[0] - S)] for _, s, h in hits], [row_seed(7, r['id']) for r, _, _ in hits],
                [{h[1]: h[2]} for _, _, h in hits], probes, setting['alpha'], device=a.device,
                max_new_total=gen['max_new_tokens'], temperature=gen['temperature'], top_p=gen['top_p']))
            stage['regenerate'] += t
    n = len(ids)
    res = {'model': a.model, 'mode': a.mode, 'tag': a.tag, 'seed': a.seed, 'method': a.method, 'prompts': n, 'batch': a.batch,
           'gpu': torch.cuda.get_device_name(a.device), 'seconds_per_prompt': sum(stage.values()) / n,
           'stages_per_prompt': {k: v / n for k, v in stage.items()}, 'fired': fired_total}
    print(json.dumps(res), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save_json(a.out, res)


if __name__ == '__main__':
    main()
