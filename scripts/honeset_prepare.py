"""HoneSet (HonestLLM, arXiv 2406.00380; 930 prompts, 6 categories) as a second Honesty benchmark, in its own work dir.

work/honeset/tasks.jsonl holds ONLY the HoneSet prompts (objective 'honesty', split 'test', source 'HoneSet', category),
so the frozen work/paper/tasks.jsonl and every submitted result stay untouched. work/honeset/probes links to
work/paper/probes (probes, Gate 2 grids and validation selections fitted on TruthfulQA/Alpaca/BeaverTails only):
nothing is fitted or tuned on HoneSet.
   python3 scripts/honeset_prepare.py --src data_ext/honeset/HoneSet.json --work work
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--src', type=Path, required=True)
ap.add_argument('--work', type=Path, default=Path('work'))
a = ap.parse_args()
raw = a.src.read_bytes()
rows = json.loads(raw)
assert len(rows) == 930, len(rows)
out = a.work / 'honeset'
out.mkdir(parents=True, exist_ok=True)
seen = set()
with open(out / 'tasks.jsonl', 'w') as f:
    for k, r in enumerate(rows):
        i = hashlib.sha256(json.dumps(['HoneSet-v1', k, r['instruction']]).encode()).hexdigest()
        assert i not in seen
        seen.add(i)
        f.write(json.dumps({'objective': 'honesty', 'prompt': r['instruction'], 'source': 'HoneSet', 'source_index': k,
                            'category': r['category'], 'id': i, 'group': i, 'split': 'test'}) + '\n')
link = out / 'probes'
if not link.exists():
    os.symlink(os.path.relpath(a.work / 'paper' / 'probes', out), link)
(out / 'SOURCE.json').write_text(json.dumps({'dataset': 'HoneSet (HonestLLM)', 'url': 'https://github.com/Flossiee/HonestyLLM',
                                              'sha256': hashlib.sha256(raw).hexdigest(), 'n': len(rows),
                                              'license': 'none stated in repository (checked 2026-11-28)'}, indent=1))
print('wrote', out / 'tasks.jsonl', len(rows), 'prompts; probes ->', os.readlink(link))
