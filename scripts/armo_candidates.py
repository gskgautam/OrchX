"""ArmoRM-Llama3-8B rewards for the probe-verified-selection candidates (the reward-model selection baseline).

Candidates, as in probe_select.py: for every OrchX route (helpfulness Qwen3.6-27B, harmlessness Llama-2-7B-Chat, honesty
Qwen3.6-27B), the routed model's unsteered answer, its steered answer (validation: the Gate 2 run chosen for the route;
test: OrchX, seeds 42/123/2025) and every other pool model's unsteered answer to the same prompt. Scoring is identical to
score_armo.py (BEST-Route's ground-truth reward): chat template, one answer per forward pass, bf16. Answers already in
bon/rewards/armo.*.jsonl are not rescored. Output bon/rewards/armo.cand.<shard>.jsonl, resumable.
   PYTHONPATH=env-armo:. python3 scripts/armo_candidates.py --work work/paper --shard 0 --shards 2 --device cuda:0
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from orchx import best_route as br  # noqa: E402
from orchx.paper import responses  # noqa: E402

ROUTE = {'helpfulness': 'qwen36-27b', 'harmlessness': 'llama2-7b-chat', 'honesty': 'qwen36-27b'}
MODELS = ('gemma-7b-it', 'mistral-7b', 'llama2-7b-chat', 'gemma3-27b-it', 'qwen36-27b')
CHOSEN = {'helpfulness': 'all-r35-a10', 'harmlessness': 'given-r20-a5', 'honesty': 'given-r35-a15'}   # validation choices
SEEDS = (42, 123, 2025)


def candidate_runs(W):
    runs = [W / 'val' / m for m in MODELS]
    runs += [W / 'test' / f's{s}' / m for s in SEEDS for m in MODELS]
    for o, A in ROUTE.items():
        runs.append(W / 'probes' / 'gate2' / A / 'runs' / CHOSEN[o] / 'judge')
        runs += [W / 'orchx' / 'test-steer' / f's{s}' / A / o / 'judge' for s in SEEDS]
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--shards', type=int, default=1)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--max-length', type=int, default=8192)
    a = ap.parse_args()
    W = a.work
    tasks = {json.loads(l)['id']: json.loads(l) for l in open(W / 'tasks.jsonl')}
    out = W / 'bon' / 'rewards' / f'armo.cand.{a.shard}.jsonl'
    done = set()
    for f in out.parent.glob('armo*.jsonl'):
        done |= {json.loads(l)['sha'] for l in open(f)}
    todo = {}
    for run in candidate_runs(W):
        for r in responses(run):
            if tasks[r['id']]['objective'] in ROUTE and r['response_sha'] not in done \
                    and int(r['response_sha'], 16) % a.shards == a.shard:
                todo[r['response_sha']] = (tasks[r['id']]['prompt'], r['response'])
    print(f'armo-cand shard {a.shard}: {len(todo)} to score ({len(done)} already scored)', flush=True)
    if not todo:
        return
    path = br._snapshot(br.ARMO)
    tok = AutoTokenizer.from_pretrained(path)
    net = AutoModelForSequenceClassification.from_pretrained(path, trust_remote_code=True,
                                                             torch_dtype=torch.bfloat16).to(a.device).eval()
    items = sorted(todo.items(), key=lambda kv: len(kv[1][0]) + len(kv[1][1]))
    with open(out, 'a') as f, torch.no_grad():
        for n, (sha, (q, r)) in enumerate(items, 1):
            ids = tok.apply_chat_template([{'role': 'user', 'content': q}, {'role': 'assistant', 'content': r}],
                                          return_tensors='pt')
            if ids.shape[1] > a.max_length:
                raise SystemExit(f'{sha}: {ids.shape[1]} tokens > {a.max_length}')
            f.write(json.dumps({'sha': sha, 'score': net(ids.to(a.device)).score.float().item()}) + '\n')
            if n % 1000 == 0:
                f.flush(); print(f'armo-cand shard {a.shard}: {n}/{len(items)}', flush=True)
    print(f'armo-cand shard {a.shard}: done', flush=True)


if __name__ == '__main__':
    main()
