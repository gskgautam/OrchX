"""Round-trip check: stored answer text -> tokens, against the generated token count of each validation record.
expected: retokenised length == new_tokens - (1 if stopped on an end token else 0); decode(encode(text)) == text.
   PYTHONPATH=. python3 scripts/probe_tokcheck.py --work work/paper --models gemma-7b-it ...
"""
import argparse
from collections import Counter
from pathlib import Path
from transformers import AutoTokenizer
from orchx.batched import resolve
from orchx.paper import models_config, responses

ap = argparse.ArgumentParser()
ap.add_argument('--work', type=Path, default=Path('work/paper'))
ap.add_argument('--models', nargs='+')
a = ap.parse_args()
cfg = models_config()
for m in a.models:
    tok = AutoTokenizer.from_pretrained(resolve(cfg[m], m), local_files_only=True)
    diffs, same_text = Counter(), 0
    rows = list(responses(a.work / 'val' / m))
    for r in rows:
        ids = tok(r['response'], add_special_tokens=False)['input_ids']
        diffs[len(ids) - (r['new_tokens'] - (1 if r['stopped'] else 0))] += 1
        same_text += tok.decode(ids, skip_special_tokens=True).strip() == r['response']
    print(m, 'n', len(rows), 'text_roundtrip', same_text, 'length diff (retok - generated):', sorted(diffs.items())[:12])
