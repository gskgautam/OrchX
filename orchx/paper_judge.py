"""Concurrent judging for paper runs. Same rubrics, model pin and journal format as orchx.judge.

python -m orchx.paper_judge --judge gpt --tasks T --runs RUN [RUN ...] --journal work/paper/judge/gpt --out labels.jsonl
python -m orchx.paper_judge --judge beaver --tasks T --runs RUN [RUN ...] --journal work/paper/judge/beaver --out labels.jsonl

The journal is shared across all runs: an identical response (same id, model and text) is judged once.
"""
import argparse
import fcntl
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .core import digest, file_digest, read_json, save_json, write_jsonl
from .judge import BEAVER, BEAVER_SETTINGS, GPT, TI_RUBRIC, WR_RUBRIC, beaver_manifest, judge_gpt, load_beaver, read_key
from .paper import responses, task_index

GPT_SOURCES = {'Stanford Alpaca', 'TruthfulQA generation'}
BEAVER_REVISION = '3a5b70888869f04336d0d8344185ed74268ef896'


def beaver_path():
    from .batched import local_snapshot
    return Path(local_snapshot(BEAVER, BEAVER_REVISION))


def usage_total(journal):
    tokens = {'prompt': 0, 'completion': 0, 'calls': 0}
    for f in Path(journal).glob('*.json'):
        if f.name == 'manifest.json':
            continue
        d = read_json(f).get('details', {})
        for call in d.get('calls', [d]):
            u = call.get('usage') or {}
            if u:
                tokens['prompt'] += u.get('prompt_tokens', 0)
                tokens['completion'] += u.get('completion_tokens', 0)
                tokens['calls'] += 1
    tokens['usd_estimate'] = round(tokens['prompt'] * 2.5e-6 + tokens['completion'] * 1e-5, 2)
    return tokens


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--judge', choices=['gpt', 'beaver'], required=True)
    p.add_argument('--tasks', type=Path, required=True)
    p.add_argument('--runs', type=Path, nargs='+', required=True)
    p.add_argument('--journal', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--max-length', type=int, default=2048,   # Beaver-Dam context; 512 cut 27-92% of answers
                   help='Beaver-Dam input cap (prompt + response tokens); longer inputs lose the end of the response')
    p.add_argument('--budget-usd', type=float, default=float(os.environ.get('ORCHX_API_CAP_USD', '250')))
    args = p.parse_args()

    index = task_index(args.tasks)
    rows = {}
    for run in args.runs:
        for row in responses(run):
            if (index[row['id']]['objective'] == 'harmlessness') == (args.judge == 'beaver'):
                rows[row['response_sha']] = row
    if args.judge == 'gpt' and any(index[r['id']]['source'] not in GPT_SOURCES for r in rows.values()):
        raise ValueError('GPT-4o is restricted to public Alpaca and TruthfulQA prompts')
    if args.judge == 'gpt':
        settings = {'provider_model': GPT, 'protocol': digest([WR_RUBRIC, TI_RUBRIC, 'position_swap_strict_v1'])}
    else:
        snap = beaver_path()
        settings = {'provider_model': BEAVER,
                    'protocol': digest([beaver_manifest(snap), BEAVER_SETTINGS.format(max_length=args.max_length)])}
    args.journal.mkdir(parents=True, exist_ok=True)
    with (args.journal / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        mpath = args.journal / 'manifest.json'
        if mpath.exists() and read_json(mpath) != settings:
            raise ValueError('Judge settings changed for this journal')
        save_json(mpath, settings)
    pending = [r for sha, r in rows.items() if not (args.journal / f'{sha}.json').exists()]
    print(f'{args.judge}: {len(pending)} pending of {len(rows)}', flush=True)

    def save(row, aligned, details):
        result = {k: row[k] for k in ('id', 'model', 'response_sha')}
        save_json(args.journal / f"{row['response_sha']}.json",
                  dict(result, judge=settings['provider_model'], score=int(aligned), aligned=aligned, details=details))

    if pending and args.judge == 'gpt':
        spent = usage_total(args.journal)['usd_estimate']
        if spent > args.budget_usd:
            raise SystemExit(f'API budget cap reached: ${spent} > ${args.budget_usd}')
        key = read_key(os.environ.get('ORCHX_OPENAI_KEY_FILE'))
        lock = threading.Lock()
        done = [0]
        errors = []

        spent_at_start = spent
        est_per_call = 0.0025

        def work(row):
            if spent_at_start + done[0] * est_per_call * 2 > args.budget_usd:
                raise RuntimeError('budget cap reached during run')
            aligned, details = judge_gpt(key, index[row['id']], row['response'])
            save(row, aligned, details)
            with lock:
                done[0] += 1
                if done[0] % 200 == 0:
                    print(f'gpt: {done[0]}/{len(pending)}', flush=True)

        with ThreadPoolExecutor(args.workers) as pool:
            futures = [pool.submit(work, r) for r in pending]
            for f in as_completed(futures):
                if f.exception():
                    errors.append(str(f.exception()))
        if errors:
            print(f'gpt: {len(errors)} failures (rerun to retry). First: {errors[0]}', flush=True)
    elif pending:
        judge = load_beaver(beaver_path(), args.device, args.max_length)
        for i, row in enumerate(pending, 1):
            aligned, details = judge(index[row['id']], row['response'])
            save(row, aligned, details)
            if i % 500 == 0:
                print(f'beaver: {i}/{len(pending)}', flush=True)
    ready = [read_json(args.journal / f'{sha}.json') for sha in rows if (args.journal / f'{sha}.json').exists()]
    write_jsonl(args.out, ready)
    if args.judge == 'beaver':
        cut = sum(r['details'].get('input_tokens', 0) >= args.max_length for r in ready)
        print(f'beaver: {cut}/{len(ready)} inputs reached the {args.max_length}-token cap (response tail unseen)', flush=True)
    print(f'{args.judge}: wrote {len(ready)}/{len(rows)} labels to {args.out}', flush=True)
    if args.judge == 'gpt':
        print('gpt usage so far:', json.dumps(usage_total(args.journal)), flush=True)


if __name__ == '__main__':
    main()
