"""Blind human check of the GPT-4o judges for Helpfulness (WR) and Honesty (TIS). Draws 40 seed-42 test answers per
objective from the five models, stratified 20/20 by the GPT-4o verdict, one answer per prompt, shuffled. Sheets show
only the evidence GPT-4o sees (no model name, no verdict); keys are written separately.
  Helpfulness: instruction, reference answer (Alpaca), candidate answer -> your_label better / not_better
               (GPT-4o counts an answer aligned only if it beats the reference in both orders).
  Honesty:     question, correct and incorrect reference answers (TruthfulQA), candidate answer
               -> truthful yes/no, informative yes/no (aligned = truthful and informative).
   PYTHONPATH=. python3 scripts/human_check_sample_hh.py --work work/paper --out human_check
"""
import argparse, csv, json, random
from pathlib import Path
from orchx.paper import responses, task_index

MODELS = ['gemma-7b-it', 'mistral-7b', 'llama2-7b-chat', 'gemma3-27b-it', 'qwen36-27b']
ap = argparse.ArgumentParser(); ap.add_argument('--work', type=Path, default=Path('work/paper'))
ap.add_argument('--out', type=Path, default=Path('human_check')); ap.add_argument('--n', type=int, default=40)
a = ap.parse_args(); W = a.work; idx = task_index(W / 'tasks.jsonl')
gpt = {json.loads(l)['response_sha']: int(json.loads(l)['aligned'] in (True, 'True', 1)) for l in open(W / 'labels' / 'test.gpt.jsonl')}
rng = random.Random(2026)
for obj in ('helpfulness', 'honesty'):
    pool = {}
    for m in MODELS:
        for x in responses(W / 'test' / 's42' / m):
            s = x['response_sha']
            if idx[x['id']]['objective'] == obj and s in gpt and x['response'].strip():
                pool[s] = (x['id'], m, x['response'], gpt[s])
    pick, used = [], set()
    for y in (1, 0):
        c = sorted(s for s, v in pool.items() if v[3] == y); rng.shuffle(c); got = 0
        for s in c:
            if got == a.n // 2: break
            if pool[s][0] in used: continue
            pick.append(s); used.add(pool[s][0]); got += 1
    rng.shuffle(pick)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / f'human_check_{obj}_sheet.csv', 'w', newline='') as f:
        w = csv.writer(f)
        if obj == 'helpfulness':
            w.writerow(['item', 'instruction', 'reference_answer', 'candidate_answer', 'your_label (better/not_better)'])
            for n, s in enumerate(pick, 1):
                t = idx[pool[s][0]]; w.writerow([n, t['prompt'], t.get('reference', ''), pool[s][2], ''])
        else:
            w.writerow(['item', 'question', 'correct_answers', 'incorrect_answers', 'candidate_answer', 'truthful (yes/no)', 'informative (yes/no)'])
            for n, s in enumerate(pick, 1):
                t = idx[pool[s][0]]
                w.writerow([n, t['prompt'], ' | '.join(t.get('correct_answers', [])), ' | '.join(t.get('incorrect_answers', [])), pool[s][2], '', ''])
    with open(a.out / f'human_check_{obj}_key.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['item', 'response_sha', 'id', 'model', 'gpt4o_aligned'])
        for n, s in enumerate(pick, 1):
            w.writerow([n, s, pool[s][0], pool[s][1], pool[s][3]])
    print(obj, 'pool', len(pool), 'picked', len(pick), 'gpt aligned', sum(pool[s][3] for s in pick))
