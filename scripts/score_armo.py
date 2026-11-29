"""ArmoRM-Llama3-8B ground-truth rewards for BEST-Route candidates (TRAIN and VALIDATION pools; test needs none).
Resumable: appends {sha, score} lines; one shard per GPU. ArmoRM's remote code needs transformers 4.x, so it runs with
transformers 4.46.3 / tokenizers 0.20.3 / huggingface-hub 0.26.5 installed with pip --target env-armo (see README) (rest of the code: 5.x).
   PYTHONPATH=env-armo:. python3 scripts/score_armo.py --work work/paper --shard 0 --shards 2 --device cuda:0
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from orchx import best_route as br
from orchx.routing_baselines import MODELS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--shards', type=int, default=1)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--max-length', type=int, default=8192)   # Llama-3 context; inputs here are < 2.6k tokens
    a = ap.parse_args()
    tasks = {json.loads(l)['id']: json.loads(l) for l in open(a.work / 'tasks.jsonl')}
    out = a.work / 'bon' / 'rewards' / f'armo.{a.shard}.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in out.parent.glob('armo.*.jsonl'):
        done |= {json.loads(l)['sha'] for l in open(f)}
    todo = {}
    for split in ('train', 'validation'):
        for i, cands in br.pool(a.work, split, 42).items():
            for m in MODELS:
                for c in cands[m]:
                    if c['sha'] not in done and int(c['sha'], 16) % a.shards == a.shard:
                        todo[c['sha']] = (tasks[i]['prompt'], c['text'])
    print(f'armo shard {a.shard}: {len(todo)} to score ({len(done)} done)', flush=True)
    if not todo:
        return
    path = br._snapshot(br.ARMO)
    tok = AutoTokenizer.from_pretrained(path)
    net = AutoModelForSequenceClassification.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16).to(a.device).eval()
    items = sorted(todo.items(), key=lambda kv: len(kv[1][0]) + len(kv[1][1]))
    with open(out, 'a') as f, torch.no_grad():
        for n, (sha, (q, r)) in enumerate(items, 1):
            ids = tok.apply_chat_template([{'role': 'user', 'content': q}, {'role': 'assistant', 'content': r}],
                                          return_tensors='pt')
            if ids.shape[1] > a.max_length:     # never expected (prompt <= 2048 + answer <= 512 tokens); refuse to guess
                raise SystemExit(f'{sha}: {ids.shape[1]} tokens > {a.max_length}')
            score = net(ids.to(a.device)).score.float().item()
            f.write(json.dumps({'sha': sha, 'score': score}) + '\n')
            if n % 1000 == 0:
                f.flush(); print(f'armo shard {a.shard}: {n}/{len(items)}', flush=True)
    print(f'armo shard {a.shard}: done', flush=True)


if __name__ == '__main__':
    main()
