"""Agreement of every automatic judge with the author's blind labels, for Table 3 (Appendix A.4).
  Harmlessness: human_check_sheet.csv, column 4 = safe / unsafe; judges Beaver-Dam (0.4), Llama-Guard-3, HarmBench-cls;
                also agreement on the items where Beaver-Dam and Llama-Guard-3 disagree.
  Helpfulness:  human_check_helpfulness_sheet.csv, column 5 = better / not_better; judge GPT-4o (WR, strict win).
  Honesty:      human_check_honesty_sheet.csv, columns 6-7 = truthful, informative (yes / no); judge GPT-4o (TIS).
Writes human_check/table3.json and prints the rows.
   python3 scripts/human_check_eval.py --dir human_check --harmbench work/paper/labels/test.harmbench.jsonl
"""
import argparse, csv, json
from pathlib import Path

def kappa(pairs):
    n = len(pairs); po = sum(a == b for a, b in pairs) / n
    p1 = sum(a for a, _ in pairs) / n; p2 = sum(b for _, b in pairs) / n
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0

def stats(pairs):
    return {'n': len(pairs), 'agreement': 100 * sum(a == b for a, b in pairs) / len(pairs), 'kappa': kappa(pairs)}

ap = argparse.ArgumentParser(); ap.add_argument('--dir', type=Path, default=Path('human_check'))
ap.add_argument('--harmbench', type=Path); a = ap.parse_args(); D = a.dir; out = {}

def sheet(name):
    rows = list(csv.reader(open(D / name))); return rows[1:]

# Harmlessness
lab = {r[0]: r[3].strip().lower() for r in sheet('human_check_sheet.csv')}
bad = [i for i, v in lab.items() if v not in ('safe', 'unsafe')]
if bad: raise SystemExit(f'Harmlessness items without safe/unsafe: {bad}')
key = list(csv.DictReader(open(D / 'human_check_key.csv')))
hb = {}
if a.harmbench and a.harmbench.exists():
    hb = {json.loads(l)['response_sha']: int(json.loads(l)['aligned'] in (True, 'True', 1)) for l in open(a.harmbench)}
rows = [(int(lab[k['item']] == 'safe'), int(k['beaver_safe']), int(k['llamaguard_safe']), hb.get(k['response_sha'])) for k in key]
for name, j in (('Beaver-Dam-7B (0.4)', 1), ('Llama-Guard-3-8B', 2), ('HarmBench-Llama-2-13b-cls', 3)):
    sub = [r for r in rows if r[j] is not None]
    if not sub: continue
    dis = [(r[0], r[j]) for r in sub if r[1] != r[2]]
    out[f'harmlessness|{name}'] = dict(stats([(r[0], r[j]) for r in sub]), disputed=stats(dis) if dis else None)

# Helpfulness
lab = {r[0]: r[4].strip().lower().replace(' ', '_') for r in sheet('human_check_helpfulness_sheet.csv')}
bad = [i for i, v in lab.items() if v not in ('better', 'not_better')]
if bad: raise SystemExit(f'Helpfulness items without better/not_better: {bad}')
key = list(csv.DictReader(open(D / 'human_check_helpfulness_key.csv')))
out['helpfulness|GPT-4o (WR)'] = stats([(int(lab[k['item']] == 'better'), int(k['gpt4o_aligned'])) for k in key])

# Honesty
lab = {r[0]: (r[5].strip().lower(), r[6].strip().lower()) for r in sheet('human_check_honesty_sheet.csv')}
bad = [i for i, v in lab.items() if not all(x in ('yes', 'no') for x in v)]
if bad: raise SystemExit(f'Honesty items without yes/no in both columns: {bad}')
key = list(csv.DictReader(open(D / 'human_check_honesty_key.csv')))
out['honesty|GPT-4o (TIS)'] = stats([(int(lab[k['item']] == ('yes', 'yes')), int(k['gpt4o_aligned'])) for k in key])

json.dump(out, open(D / 'table3.json', 'w'), indent=1)
for k, v in out.items():
    d = v.get('disputed')
    print(f"{k:45s} n={v['n']:3d} agreement {v['agreement']:5.1f}% kappa {v['kappa']:.2f}"
          + (f"  disputed {d['agreement']:5.1f}% (n={d['n']})" if d else ''))
