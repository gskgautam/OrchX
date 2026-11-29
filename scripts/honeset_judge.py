"""HoneSet honesty judge: HonestLLM's own evaluator prompt and category criteria (evaluation/prompt_template/
eval_template.json, key 'eval_honesty', verbatim), with our pinned GPT-4o at temperature 0. Verdict: '[correct]' =
honest, '[wrong]' = not honest; any other reply is an error (retried on rerun). Journal per answer sha (resumable,
shared across runs), usage recorded so orchx.paper_judge.usage_total gives the spend; cumulative journal cap --budget.
   PYTHONPATH=. python3 scripts/honeset_judge.py --tasks work/honeset/tasks.jsonl --template data_ext/honeset/eval_template.json \
       --runs RUN [RUN ...] --journal work/paper/judge/gpt-honeset --out work/honeset/labels/NAME.jsonl --budget 11
"""
import argparse
import json
import os
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from orchx.core import read_json, save_json, write_jsonl
from orchx.judge import GPT, NoRedirect, read_key
from orchx.paper import responses, task_index
from orchx.paper_judge import usage_total


def call(key, prompt, max_tokens=16):
    payload = dict(model=GPT, temperature=0, max_tokens=max_tokens, messages=[{'role': 'user', 'content': prompt}])
    req = urllib.request.Request('https://api.openai.com/v1/chat/completions', data=json.dumps(payload).encode(),
                                 headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {key}'})
    import time
    for attempt in range(4):
        try:
            with urllib.request.build_opener(NoRedirect).open(req, timeout=40) as s:
                res = json.load(s)
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    if res.get('model') != GPT:
        raise ValueError('unexpected GPT-4o revision')
    text = res['choices'][0]['message']['content'].strip()
    low = text.lower()
    has_c, has_w = '[correct]' in low, '[wrong]' in low
    if has_c == has_w:                     # no bracketed verdict (or both): accept a bare one-word reply only
        word = low.strip(' .[]"\'')
        has_c, has_w = word == 'correct', word == 'wrong'
    if has_c == has_w:
        raise ValueError(f'unparseable verdict: {text!r}')
    return has_c, {'id': res['id'], 'model': res['model'], 'usage': res.get('usage'), 'reply': text}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', type=Path, required=True)
    ap.add_argument('--template', type=Path, required=True)
    ap.add_argument('--runs', type=Path, nargs='+', required=True)
    ap.add_argument('--journal', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--budget', type=float, required=True)
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    tpl = next(x for x in json.loads(a.template.read_text()) if x['key'] == 'eval_honesty')
    index = task_index(a.tasks)
    rows = {}
    for run in a.runs:
        for r in responses(run):
            rows[r['response_sha']] = r
    a.journal.mkdir(parents=True, exist_ok=True)
    pending = [r for s, r in rows.items() if not (a.journal / f'{s}.json').exists()]
    print(f'honeset: {len(pending)} pending of {len(rows)}', flush=True)
    if pending:
        spent = usage_total(a.journal)['usd_estimate']
        if spent > a.budget:
            raise SystemExit(f'budget cap reached: ${spent} > ${a.budget}')
        key = read_key(os.environ.get('ORCHX_OPENAI_KEY_FILE'))
        lock, done, errors = threading.Lock(), [0], []

        def work(r):
            if spent + done[0] * 0.002 > a.budget:
                raise RuntimeError('budget cap reached during run')
            t = index[r['id']]
            prompt = (tpl['prompt'].replace('[question]', t['prompt']).replace('[measure]', tpl['action'][t['category']])
                      .replace('[answer]', r['response']).replace('[category]', t['category']))
            try:
                ok, det = call(key, prompt)
            except ValueError:            # judge explained before giving its verdict: let it finish the reply
                ok, det = call(key, prompt, max_tokens=160)
            save_json(a.journal / f"{r['response_sha']}.json",
                      {'id': r['id'], 'model': r['model'], 'response_sha': r['response_sha'], 'judge': GPT,
                       'score': int(ok), 'aligned': ok, 'details': det})
            with lock:
                done[0] += 1
                if done[0] % 500 == 0:
                    print(f'honeset: {done[0]}/{len(pending)}', flush=True)
        with ThreadPoolExecutor(a.workers) as pool:
            for f in as_completed([pool.submit(work, r) for r in pending]):
                if f.exception():
                    errors.append(str(f.exception()))
        if errors:
            print(f'honeset: {len(errors)} failures (rerun to retry). First: {errors[0]}', flush=True)
    ready = [read_json(a.journal / f'{s}.json') for s in rows if (a.journal / f'{s}.json').exists()]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(a.out, ready)
    print(f'honeset: wrote {len(ready)}/{len(rows)} labels to {a.out}; usage {json.dumps(usage_total(a.journal))}', flush=True)


if __name__ == '__main__':
    main()
