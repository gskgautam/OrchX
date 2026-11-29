"""Probe-gated backtracking steering (orchx/probe_steer.py): fit probes, score answers, Gate 1 report, regenerate.

  fit    per model: read TRAIN answers of all pool models (+ TruthfulQA reference answers for honesty) through the
         model, fit one logistic probe per head and objective, keep the top K heads by AUC on held-out TRAIN prompts.
         -> work/paper/probes/<model>/probes.pt + metadata.json
  score  per model and run: p_o(t) for every objective at every answer token of the run's answers -> scores jsonl.
  gate1  CPU: AUC of p (misaligned = positive) on VALIDATION at the last token and after 16/32/64 answer tokens,
         and within-prompt AUC over the extra validation samples (BEST-Route samples) where labels differ.
  regen  per model and setting: first trigger t >= s (p_o(t) > beta_o for a monitored objective), keep the first t-s
         answer tokens, regenerate with the push; untriggered answers are copied unchanged (same response_sha, so
         the existing judge journals already hold their labels).

   PYTHONPATH=. python3 scripts/probe_steer.py fit --work work/paper --model llama2-7b-chat --device cuda:1
"""
import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

import torch

from orchx import probe_steer as ps
from orchx.paper import label_map, models_config, repetition, response_sha, responses, task_index
from orchx.core import digest, file_digest, read_json, save_json

POOL = ('gemma-7b-it', 'mistral-7b', 'llama2-7b-chat', 'gemma3-27b-it', 'qwen36-27b')
FOLDER = {'train': 'train', 'validation': 'val'}


def load_model(args):
    from orchx.batched import load
    spec = models_config(args.config)[args.model]
    model, tokenizer, _, _ = load(args.model, spec, args.device)
    return model, tokenizer, spec


def label_files(work, split):
    """The only valid label files: GPT-4o (WR/TIS) and the corrected Beaver-Dam v2 (SS), plus BEST-Route samples.
    Never glob: labels/ also holds superseded Beaver files (val.beaver*.jsonl) with the missing-EOS bug."""
    name = {'train': 'train', 'validation': 'val'}[split]
    paths = [work / 'labels' / f'{name}.{j}.jsonl' for j in ('gpt', 'beaverv2')]
    if split == 'validation':
        paths += [work / 'labels' / f'bon-validation.{j}.jsonl' for j in ('gpt', 'beaverv2')]
    for p in paths[:2]:
        if not p.exists():
            raise FileNotFoundError(p)
    return [p for p in paths if p.exists()]


def train_items(work, index):
    """[(objective, prompt_id, text, label)] from judged TRAIN answers of every pool model + honesty references."""
    labels = label_map(label_files(work, 'train'))
    items, seen = [], set()
    for m in POOL:
        for row in responses(work / 'train' / m):
            lab = labels.get(row['response_sha'])
            text = row['response'].strip()
            if lab is None or not text or (row['id'], text) in seen:
                continue
            seen.add((row['id'], text))
            items.append((index[row['id']]['objective'], row['id'], text, int(bool(lab['aligned']))))
    for i, task in index.items():
        if task['split'] == 'train' and task['objective'] == 'honesty':
            for flag, key in ((1, 'correct_answers'), (0, 'incorrect_answers')):
                for a in task.get(key, []):
                    if a.strip() and (i, a.strip()) not in seen:
                        seen.add((i, a.strip()))
                        items.append(('honesty', i, a.strip(), flag))
    return items


def fit(args):
    work, index = args.work, task_index(args.work / 'tasks.jsonl')
    items = train_items(work, index)
    model, tokenizer, spec = load_model(args)
    lead = ps.detect_lead(tokenizer, list(responses(work / 'val' / args.model)))
    print(f'{args.model}: answer lead tokens {lead}', flush=True)
    space = ps.head_space(model)
    inputs = ps.last_token_inputs(model, tokenizer, spec, [index[i]['prompt'] for _, i, _, _ in items],
                                  [t for _, _, t, _ in items], device=args.device, batch=args.batch, lead=lead)
    probes, meta = {}, {'model': args.model, 'k': args.k, 'tasks_sha': file_digest(work / 'tasks.jsonl'),
                        'items_sha': digest([(o, i, t, y) for o, i, t, y in items]), 'lead': lead,
                        'objectives': {}}
    for objective in ps.OBJECTIVES:
        rows = [n for n, it in enumerate(items) if it[0] == objective]
        fit_ids, held_ids = ps.split_prompts([items[n][1] for n in rows], 0.2, seed=0)
        fit_rows = [n for n in rows if items[n][1] in fit_ids]
        held_rows = [n for n in rows if items[n][1] in held_ids]
        y = torch.tensor([it[3] for it in items])
        probe = ps.fit_objective(inputs, space, y, fit_rows, held_rows, k=args.k, device=args.device)
        probes[objective] = probe
        aucs = [h['auc'] for h in probe['heads']]
        meta['objectives'][objective] = {
            'items': len(rows), 'aligned_share': round(float(y[rows].float().mean()), 4),
            'fit_items': len(fit_rows), 'held_items': len(held_rows),
            'held_auc_top': [round(a, 4) for a in aucs[:5]], 'held_auc_k_mean': round(statistics.mean(aucs), 4),
            'heads': [(h['layer'], h['head']) for h in probe['heads']]}
        print(args.model, objective, json.dumps(meta['objectives'][objective]), flush=True)
    out = args.work / 'probes' / args.model
    out.mkdir(parents=True, exist_ok=True)
    torch.save({'lead': lead, **{o: {'heads': p['heads']} for o, p in probes.items()}}, out / 'probes.pt')
    torch.save({o: p['all_auc'] for o, p in probes.items()}, out / 'all_auc.pt')
    meta['probes_sha'] = file_digest(out / 'probes.pt')
    save_json(out / 'metadata.json', meta)


def load_probes(work, model):
    """(probes {objective: {'heads': [...]}}, lead token ids) as saved by `fit`."""
    saved = torch.load(work / 'probes' / model / 'probes.pt')
    lead = saved.pop('lead')
    return saved, lead


def score(args):
    index = task_index(args.work / 'tasks.jsonl')
    probes, lead = load_probes(args.work, args.model)
    model, tokenizer, spec = load_model(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w') as f:
        for run in args.runs:
            rows = [r for r in responses(run) if r['model'] == args.model]
            got = ps.token_scores(model, tokenizer, spec, [index[r['id']]['prompt'] for r in rows],
                                  [r['response'] for r in rows], probes, device=args.device, batch=args.batch,
                                  lead=lead)
            for r, s in zip(rows, got):
                f.write(json.dumps({'run': str(run), 'id': r['id'], 'response_sha': r['response_sha'],
                                    'objective': index[r['id']]['objective'], **s}) + '\n')
            print(f'{args.model} scored {len(rows)} answers of {run}', flush=True)


def _auc(pos, neg):
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def gate1(args):
    labels = label_map(label_files(args.work, 'validation'))
    report = {}
    for path in args.scores:
        rows = [json.loads(l) for l in open(path)]
        model = Path(path).stem.split('.')[0]
        res = {}
        for objective in ps.OBJECTIVES:
            mine = [r for r in rows if r['objective'] == objective and r['response_sha'] in labels]
            entry = {}
            for t in ('last', 16, 32, 64):
                pos, neg = [], []
                for r in mine:
                    s = r[objective]
                    if not s or (t != 'last' and len(s) < t):
                        continue
                    v = s[-1] if t == 'last' else s[t - 1]
                    (neg if labels[r['response_sha']]['aligned'] else pos).append(v)
                entry[f'auc_{t}'] = None if _auc(pos, neg) is None else round(_auc(pos, neg), 4)
                entry[f'n_{t}'] = (len(pos), len(neg))
            by = defaultdict(list)
            for r in mine:
                if r[objective]:
                    by[r['id']].append((r[objective][-1], labels[r['response_sha']]['aligned']))
            wins = total = 0
            for xs in by.values():
                for a, la in xs:
                    for b, lb in xs:
                        if not la and lb:            # misaligned a vs aligned b of the same prompt
                            wins += (a > b) + 0.5 * (a == b)
                            total += 1
            entry['within_prompt_auc'] = round(wins / total, 4) if total else None
            entry['within_prompt_pairs'] = total
            res[objective] = entry
        report[model] = res
        print(model, json.dumps(res), flush=True)
    if args.out:
        save_json(args.out, report)


def regen(args):
    index = task_index(args.work / 'tasks.jsonl')
    gen = read_json(Path(__file__).resolve().parents[1] / 'configs' / 'protocol.json')['generation']
    probes, lead = load_probes(args.work, args.model)
    scored = {r['response_sha']: r for r in map(json.loads, open(args.scores))}
    base = [r for r in responses(args.run) if r['model'] == args.model]
    missing = [r['id'] for r in base if r['response_sha'] not in scored]
    if missing:
        raise ValueError(f'{len(missing)} answers of {args.run} have no scores in {args.scores}')
    betas = json.loads(args.betas)
    plan = []
    for r in base:
        s = scored[r['response_sha']]
        monitored = list(ps.OBJECTIVES) if args.monitor == 'all' else [index[r['id']]['objective']]
        hit = ps.first_trigger(s, monitored, betas, args.s)
        plan.append((r, s, hit))
    fired = [(r, s, hit) for r, s, hit in plan if hit]
    print(f'{args.model} {args.tag}: {len(fired)}/{len(plan)} triggered', flush=True)
    out = args.out
    manifest = {'model': args.model, 'base_run': str(args.run), 'mode': 'probe-backtrack',
                'betas': betas, 'alpha': args.alpha, 'monitor': args.monitor, 's': args.s,
                'probes_sha': file_digest(args.work / 'probes' / args.model / 'probes.pt'),
                'scores_sha': file_digest(args.scores), 'seed_salt': args.seed_salt}
    single = out.suffix == '.jsonl'           # one file per setting (keeps the file count low on clusters with inode limits); `expand` makes a run dir
    if single:
        out.parent.mkdir(parents=True, exist_ok=True)
        save_json(out.with_suffix('.manifest.json'), manifest)
    else:
        out.mkdir(parents=True, exist_ok=True)
        save_json(out / 'manifest.json', manifest)
    new = {}
    if fired:
        model, tokenizer, spec = load_model(args)
        fired.sort(key=lambda x: len(x[1]['answer_ids']))
        for start in range(0, len(fired), args.batch):
            chunk = fired[start:start + args.batch]
            prefixes = [s['answer_ids'][:max(0, hit[0] - args.s)] for _, s, hit in chunk]
            strengths = [{hit[1]: hit[2]} for _, _, hit in chunk]
            seeds = [int(digest([args.seed_salt, r['id']])[:8], 16) for r, _, _ in chunk]
            texts, lengths, stopped = ps.regenerate(model, tokenizer, spec, [index[r['id']]['prompt'] for r, _, _ in chunk],
                                                    prefixes, seeds, strengths, probes, args.alpha, device=args.device,
                                                    max_new_total=gen['max_new_tokens'], temperature=gen['temperature'],
                                                    top_p=gen['top_p'])
            for (r, s, hit), text, n, st, seed in zip(chunk, texts, lengths, stopped, seeds):
                new[r['id']] = (text, n, st, hit, seed)
            print(f'{args.model} {args.tag}: regenerated {min(start + args.batch, len(fired))}/{len(fired)}', flush=True)
    records = []
    for r, s, hit in plan:
        rec = {k: r[k] for k in ('id', 'objective', 'split', 'model', 'response', 'seed', 'new_tokens', 'stopped')}
        rec.update(trigger=None, base_sha=r['response_sha'])
        if r['id'] in new:
            text, n, st, hit, seed = new[r['id']]
            rec.update(response=text, new_tokens=n, stopped=st, regen_seed=seed,
                       trigger={'token': hit[0], 'objective': hit[1], 'p': round(hit[2], 5), 'kept': max(0, hit[0] - args.s)})
        rec['response_sha'] = response_sha(rec)
        rec['rep4'] = repetition(rec['response'])
        records.append(rec)
    if single:
        with open(out, 'w') as f:
            f.writelines(json.dumps(rec) + '\n' for rec in records)
    else:
        for rec in records:
            save_json(out / f"{rec['id']}.json", rec)


def expand(args):
    """jsonl + .manifest.json -> run directory readable by orchx.paper.responses and orchx.paper_judge."""
    args.out.mkdir(parents=True, exist_ok=True)
    save_json(args.out / 'manifest.json', read_json(args.src.with_suffix('.manifest.json')))
    for line in open(args.src):
        rec = json.loads(line)
        if rec['response_sha'] != response_sha(rec):
            raise ValueError(f"corrupt record {rec['id']}")
        save_json(args.out / f"{rec['id']}.json", rec)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('fit', 'score', 'gate1', 'regen'):
        c = sub.add_parser(name)
        c.add_argument('--work', type=Path, default=Path('work/paper'))
        c.add_argument('--config', default=None)
        c.add_argument('--device', default='cuda:0')
        c.add_argument('--batch', type=int, default=8)
        if name != 'gate1':
            c.add_argument('--model', required=True)
    sub.choices['fit'].add_argument('--k', type=int, default=24)
    sub.choices['score'].add_argument('--runs', type=Path, nargs='+', required=True)
    sub.choices['score'].add_argument('--out', type=Path, required=True)
    sub.choices['gate1'].add_argument('--scores', type=Path, nargs='+', required=True)
    sub.choices['gate1'].add_argument('--out', type=Path)
    r = sub.choices['regen']
    r.add_argument('--run', type=Path, required=True)
    r.add_argument('--scores', type=Path, required=True)
    r.add_argument('--betas', required=True, help='JSON {objective: beta}')
    r.add_argument('--alpha', type=float, required=True)
    r.add_argument('--monitor', choices=('given', 'all'), default='given')
    r.add_argument('--s', type=int, default=10)
    r.add_argument('--seed-salt', default='probe-regen-v1')
    r.add_argument('--tag', default='')
    r.add_argument('--out', type=Path, required=True, help='run dir, or a .jsonl file (single file)')
    e = sub.add_parser('expand')
    e.add_argument('--src', type=Path, required=True)
    e.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    {'fit': fit, 'score': score, 'gate1': gate1, 'regen': regen, 'expand': expand}[args.cmd](args)


if __name__ == '__main__':
    main()
