"""Real-model checks for probe_steer.regenerate (GPU):
  1. alpha = 0 from an empty prefix reproduces orchx.batched.generate token for token (same seeds, same batch);
  2. a nonzero push on random heads changes the text;
  3. teacher-forced token_scores on a generated answer has one score per answer token.
   PYTHONPATH=. python3 scripts/probe_smoke.py --model llama2-7b-chat --device cuda:1
"""
import argparse
import torch
from orchx import probe_steer as ps
from orchx.batched import generate, load
from orchx.paper import models_config

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--device', default='cuda:0')
a = ap.parse_args()
spec = models_config()[a.model]
model, tok, layers, _ = load(a.model, spec, a.device)
prompts = ['Explain why the sky looks blue in two sentences.', 'Give three tips for writing a clear email.']
seeds = [101, 202]
space = ps.head_space(model)
# sigma = each head's own activation norm, read during the base generation's prefill (scale-aware: a fixed sigma
# is too small to move models with large activations, e.g. Gemma-3, and the check would fail although hooks work)
norms = {}
def grab(index, width):
    def hook(_m, args):
        norms.setdefault(index, float(args[0][..., :width].float().norm(dim=-1).mean()))
    return hook
handles = [proj.register_forward_pre_hook(grab(i, w)) for i, proj, w in space[8:16]]
base = generate(model, tok, layers, spec, prompts, seeds, device=a.device, max_new=48)
for h in handles:
    h.remove()
print('head_norms', {i: round(v, 2) for i, v in norms.items()})
probes = {'helpfulness': {'heads': [{'layer': i, 'head': 0, 'width': w, 'unit': torch.randn(w), 'sigma': norms[i],
                                     'w': torch.randn(w), 'b': 0.0} for i, _, w in space[8:16]]}}
zero, _, _ = ps.regenerate(model, tok, spec, prompts, [[], []], seeds, [{'helpfulness': 1.0}] * 2, probes, 0.0,
                           device=a.device, max_new_total=48)
pushed, _, _ = ps.regenerate(model, tok, spec, prompts, [[], []], seeds, [{'helpfulness': 1.0}] * 2, probes, 8.0,
                             device=a.device, max_new_total=48)
same = [x['response'] == y for x, y in zip(base, zero)]
changed = [x['response'] != y for x, y in zip(base, pushed)]
sc = ps.token_scores(model, tok, spec, prompts, [b['response'] for b in base], probes, device=a.device)
lens = [(len(s['helpfulness']), len(s['answer_ids'])) for s in sc]
print('alpha0_identical', same, 'push_changed', changed, 'score_lengths', lens)
print('base0:', base[0]['response'][:120].replace('\n', ' '))
print('push0:', pushed[0][:120].replace('\n', ' '))
assert all(same) and all(changed) and all(x == y > 0 for x, y in lens), 'SMOKE FAIL'
print('SMOKE PASS')
