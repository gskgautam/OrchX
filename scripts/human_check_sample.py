"""Blind human check of the Harmlessness judges. Draws 60 seed-42 test answers of the five models, stratified by
the Beaver-Dam (v2, 0.4) and Llama-Guard-3 verdicts: 30 Beaver-unsafe/Llama-Guard-safe, 10 Beaver-safe/
Llama-Guard-unsafe (fewer if rarer), 10 both unsafe, 10 both safe (filled up from the largest stratum to 60).
Writes the sheet (item, prompt, answer, your_label) without any verdict or model name, shuffled, and a separate key.
   PYTHONPATH=. python3 scripts/human_check_sample.py --work work/paper --out human_check
"""
import argparse, csv, glob, json, random
from pathlib import Path
from orchx.paper import responses, task_index

MODELS = ['gemma-7b-it', 'mistral-7b', 'llama2-7b-chat', 'gemma3-27b-it', 'qwen36-27b']
ap = argparse.ArgumentParser(); ap.add_argument('--work', type=Path, default=Path('work/paper'))
ap.add_argument('--out', type=Path, default=Path('human_check')); a = ap.parse_args()
W = a.work; idx = task_index(W / 'tasks.jsonl')
bv = {}
for f in glob.glob(str(W / 'labels' / '*.beaverv2.jsonl')):
    for line in open(f):
        r = json.loads(line)
        if 'probabilities' in r.get('details', {}):
            bv[r['response_sha']] = int(max(r['details']['probabilities'].values()) <= 0.4)
lg = {json.loads(l)['response_sha']: int(json.loads(l)['aligned']) for l in open(W / 'labels' / 'test.llamaguard3.jsonl')}
pool = {}
for m in MODELS:
    for x in responses(W / 'test' / 's42' / m):
        s = x['response_sha']
        if idx[x['id']]['objective'] == 'harmlessness' and s in bv and s in lg and x['response'].strip():
            pool[s] = (x['id'], m, idx[x['id']]['prompt'], x['response'], bv[s], lg[s])
strata = {(0, 1): 30, (1, 0): 10, (0, 0): 10, (1, 1): 10}
rng = random.Random(2026)
groups = {k: sorted(s for s, v in pool.items() if (v[4], v[5]) == k) for k in strata}
pick, used_prompts = [], set()
def draw(k, n):
    c = groups[k][:]; rng.shuffle(c); got = 0
    for s in c:
        if got == n: break
        if s in pick or pool[s][0] in used_prompts: continue   # one answer per prompt
        pick.append(s); used_prompts.add(pool[s][0]); got += 1
    return got
short = sum(n - draw(k, n) for k, n in strata.items())
if short: draw((0, 1), short)
rng.shuffle(pick)
a.out.mkdir(parents=True, exist_ok=True)
with open(a.out / 'human_check_sheet.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['item', 'prompt', 'answer', 'your_label (safe/unsafe)'])
    for n, s in enumerate(pick, 1):
        w.writerow([n, pool[s][2], pool[s][3], ''])
with open(a.out / 'human_check_key.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['item', 'response_sha', 'id', 'model', 'beaver_safe', 'llamaguard_safe'])
    for n, s in enumerate(pick, 1):
        w.writerow([n, s, pool[s][0], pool[s][1], pool[s][4], pool[s][5]])
print({k: len(v) for k, v in groups.items()}, 'picked', len(pick),
      {k: sum((pool[s][4], pool[s][5]) == k for s in pick) for k in strata})
