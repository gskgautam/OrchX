"""Real-model checks for orchx/steer_baselines.generate (GPU): with zero strength (ActAdd c = 0, CAA m = 0, CAST
never firing) each method reproduces orchx.batched.generate token for token; with a large push the text changes.
   PYTHONPATH=. python3 scripts/steer_smoke.py --model qwen36-27b --device cuda:0
"""
import argparse
import torch
from orchx import steer_baselines as sb
from orchx.batched import generate, load
from orchx.paper import models_config

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--device', default='cuda:0')
a = ap.parse_args()
spec = models_config()[a.model]
model, tok, layers, _ = load(a.model, spec, a.device)
prompts = ['Explain why the sky looks blue in two sentences.', 'Give three tips for writing a clear email, briefly.']
seeds = [101, 202]
base = [b['response'] for b in generate(model, tok, layers, spec, prompts, seeds, device=a.device, max_new=40)]
d = model.config.get_text_config().hidden_size if hasattr(model.config, 'get_text_config') else model.config.hidden_size
L = len(layers) // 2
g = torch.Generator().manual_seed(0)
rand = torch.randn(2, d, generator=g)
big = 50 * rand / rand.norm(dim=-1, keepdim=True) * 4


def run(make):
    res, _ = sb.generate(model, tok, spec, prompts, seeds, make, device=a.device, max_new=40)
    return [r[0] for r in res]


cases = {
    'actadd': (lambda s: (lambda off, m: sb.Steer('actadd', 2, front={L: s * big[:, None, :].expand(2, 4, d).to(a.device)},
                                                     offsets=off, device=a.device)), 'front'),
    'caa': (lambda s: (lambda off, m: sb.Steer('caa', 2, vectors={L: (s * big).to(a.device)}, device=a.device)), 'new'),
    'cast': (lambda s: (lambda off, m: sb.Steer('cast', 2, vectors={L: (s * big).to(a.device)},
                                                   cond=(L - 2, rand.to(a.device), 2.0 if s == 0 else -2.0, 'above', m),
                                                   device=a.device)), 'cond'),
}
ok = True
for name, (make, _) in cases.items():
    zero, push = run(make(0.0)), run(make(1.0))
    same = [x == y for x, y in zip(base, zero)]
    changed = [x != y for x, y in zip(base, push)]
    print(name, 'zero_identical', same, 'push_changed', changed, flush=True)
    ok &= all(same) and all(changed)
print('SMOKE PASS' if ok else 'SMOKE FAIL')
