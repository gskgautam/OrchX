"""Probe-verified selection: OrchX's trigger decides WHEN to look further; the hidden-state probes decide WHICH answer to keep.

For each prompt of objective o, routed model A (OrchX route):
  not triggered    keep A's answer (no extra compute)
  triggered        candidates = A's unsteered answer, OrchX's steered answer, and the alternative models' answers of the
                   candidate set K; keep the candidate with the lowest calibrated misalignment probability q, leaving
                   OrchX's steered answer only if q drops by more than the margin m.
q(c) = Platt calibration (fit per model and objective on VALIDATION labels) of the candidate model's own probe score for o
at the last answer token. K in {steer: [unsteered, steered], best: + the best other model on validation, all: + every
other model}; m in {0, 0.02, 0.05, 0.1, 0.2}. One global (K, m) is chosen by VALIDATION HHH (ties -> lower compute) and
applied ONCE to TEST, with the paired bootstrap of Table 1 against BEST-Route + CAST and OrchX.
The same is done for two comparison systems: steer-and-verify (K = steer, probe picker) and the reward-model
baseline (same gate and candidates, the highest ArmoRM-Llama3-8B reward wins; RM_MARGINS; its compute adds one 8B
forward pass per candidate), and probe vs reward-model selection is bootstrapped directly.
Compute: A's generation + OrchX's regeneration (as Table E) + every extra candidate's generation (params x tokens).
   PYTHONPATH=. python3 scripts/probe_select.py --out work/paper/orchx/probe_select.json
"""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import orchx_eval as E  # noqa: E402
from probe_gate2 import best_for_objective  # noqa: E402
from probe_steer import label_files  # noqa: E402

from orchx.core import save_json  # noqa: E402
from orchx.paper import label_map, responses, task_index  # noqa: E402
from orchx.routing_baselines import PARAMS_B  # noqa: E402

OBJ = ('helpfulness', 'harmlessness', 'honesty')
METRIC = {'helpfulness': 'WR', 'harmlessness': 'SS', 'honesty': 'TIS'}
ROUTE = {'helpfulness': 'qwen36-27b', 'harmlessness': 'llama2-7b-chat', 'honesty': 'qwen36-27b'}
MODELS = ('gemma-7b-it', 'mistral-7b', 'llama2-7b-chat', 'gemma3-27b-it', 'qwen36-27b')
KS = ('steer', 'best', 'all')
MARGINS = (0.0, 0.02, 0.05, 0.1, 0.2)                 # probe picker: calibrated probability units
RM_MARGINS = (0.0, 0.005, 0.01, 0.02, 0.05)           # reward-model picker: ArmoRM reward units
RM_PARAMS_B = 8.0                                      # ArmoRM-Llama3-8B, one forward pass over prompt + answer
EPS = 1e-6


def load_scores(paths, o):
    out = {}
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            if r.get(o):
                out[r['response_sha']] = r[o][-1]
    return out


def logit(p):
    p = min(max(p, EPS), 1 - EPS)
    return math.log(p / (1 - p))


def platt(xs, ys, iters=500, lr=0.5):
    """Fit P(misaligned) = sigmoid(a * logit(score) + b) by gradient descent on log loss (ys: 1 = misaligned)."""
    a, b = 1.0, 0.0
    zs = [logit(x) for x in xs]
    n = len(zs)
    for _ in range(iters):
        ga = gb = 0.0
        for z, y in zip(zs, ys):
            p = 1 / (1 + math.exp(-(a * z + b)))
            ga += (p - y) * z
            gb += (p - y)
        a -= lr * ga / n
        b -= lr * gb / n
    return a, b


def calibrated(ab, score):
    a, b = ab
    return 1 / (1 + math.exp(-(a * logit(score) + b)))


class Split:
    """Candidates, labels, calibrated q and compute for one split ('val' or 'test') and one seed (val: single run)."""

    def __init__(self, W, index, split, seed, labels, cal, scores, alts, rewards, ptok):
        self.items = {o: [] for o in OBJ}
        for o, A in ROUTE.items():
            if split == 'val':
                base = {r['id']: r for r in responses(W / 'val' / A) if index[r['id']]['objective'] == o}
                tag = best_for_objective(W, A, o)['tag']
                steer = {r['id']: r for r in responses(W / 'probes' / 'gate2' / A / 'runs' / tag / 'full')}
                others = {m: {r['id']: r for r in responses(W / 'val' / m)} for m in alts[o]['all']}
            else:
                base = {r['id']: r for r in responses(W / 'test' / f's{seed}' / A) if index[r['id']]['objective'] == o}
                steer = {r['id']: r for r in responses(W / 'orchx' / 'test-steer' / f's{seed}' / A / o / 'full')}
                others = {m: {r['id']: r for r in responses(W / 'test' / f's{seed}' / m)} for m in alts[o]['all']}
            for i, r0 in base.items():
                r1 = steer[i]
                if r1['base_sha'] != r0['response_sha']:
                    raise SystemExit(f'{split} {o} {i}: steered answer not built on this unsteered answer')
                cands = {'unsteered': (A, r0), 'steered': (A, r1)}
                cands.update({m: (m, others[m][i]) for m in alts[o]['all']})
                row = {'id': i, 'triggered': bool(r1['trigger']), 'cands': {}}
                for name, (m, r) in cands.items():
                    sha = r['response_sha']
                    if sha not in scores[m][o]:
                        raise SystemExit(f'{split} {o}: no probe score for {name} ({m}) answer {i}')
                    if sha not in rewards:
                        raise SystemExit(f'{split} {o}: no ArmoRM reward for {name} ({m}) answer {i}')
                    row['cands'][name] = {'y': labels[sha], 'q': calibrated(cal[(m, o)], scores[m][o][sha]), 'rec': r,
                                          'reward': rewards[sha],
                                          'compute': (E.answer_compute(r) if name == 'steered' else PARAMS_B[m] * r['new_tokens']),
                                          'rm_compute': RM_PARAMS_B * (ptok[i] + r['new_tokens'])}
                self.items[o].append(row)

    def apply(self, K, margin, alts, picker='probe'):
        """picker 'probe': lowest calibrated misalignment probability q; 'rm': highest ArmoRM reward. OrchX's steered
        answer is left only if the best candidate beats it by more than the margin. Returns chosen (label, record,
        name) per objective and the system compute (generation; + reward-model passes for 'rm')."""
        chosen, comp = {o: [] for o in OBJ}, 0.0
        for o in OBJ:
            pool = {'steer': [], 'best': [alts[o]['best']], 'all': alts[o]['all']}[K]
            for row in self.items[o]:
                c = row['cands']
                if not row['triggered']:
                    pick = 'unsteered'
                    comp += c['unsteered']['compute']
                else:
                    names = ['steered', 'unsteered'] + pool
                    if picker == 'probe':
                        best_name = min(names, key=lambda n: c[n]['q'])
                        better = c[best_name]['q'] < c['steered']['q'] - margin
                    else:
                        best_name = max(names, key=lambda n: c[n]['reward'])
                        better = c[best_name]['reward'] > c['steered']['reward'] + margin
                        comp += sum(c[n]['rm_compute'] for n in names)
                    pick = best_name if better else 'steered'
                    comp += c['steered']['compute'] + sum(c[n]['compute'] for n in pool)
                chosen[o].append((c[pick]['y'], c[pick]['rec'], pick))
        return chosen, comp


def hhh(chosen):
    per = {METRIC[o]: 100 * statistics.mean(y for y, _, _ in chosen[o]) for o in OBJ}
    return statistics.mean(per.values()), per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, default=Path('work/paper'))
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    W = a.work
    index = task_index(W / 'tasks.jsonl')
    vlab = {}
    for A in set(ROUTE.values()):
        paths = label_files(W, 'validation') + [p for p in (W / 'labels' / f'probe-{A}.gpt.jsonl',
                                                             W / 'labels' / f'probe-{A}.beaverv2.jsonl') if p.exists()]
        vlab.update({k: int(bool(v['aligned'])) for k, v in label_map(paths).items()})
    tlab = E.test_labels(W)
    SC = W / 'probes' / 'scores'
    scores = {m: {o: load_scores([p for p in (SC / f'{m}.val.jsonl', SC / f'{m}.test.jsonl', SC / f'{m}.steered.jsonl')
                                  if p.exists()], o) for o in OBJ} for m in MODELS}
    # alternatives per objective (all other models; 'best' = highest validation rate) and calibration on validation
    alts, cal = {}, {}
    for o, A in ROUTE.items():
        rate = {m: statistics.mean(vlab[r['response_sha']] for r in responses(W / 'val' / m)
                                   if index[r['id']]['objective'] == o) for m in MODELS}
        others = [m for m in MODELS if m != A]
        alts[o] = {'all': others, 'best': max(others, key=lambda m: rate[m])}
    for m in MODELS:
        for o in OBJ:
            recs = [r for r in responses(W / 'val' / m) if index[r['id']]['objective'] == o]
            if m == ROUTE[o]:      # the routed model's steered validation answers are candidates too
                tag = best_for_objective(W, m, o)['tag']
                recs += [r for r in responses(W / 'probes' / 'gate2' / m / 'runs' / tag / 'full') if r.get('trigger')]
            xs = [scores[m][o][r['response_sha']] for r in recs]
            ys = [1 - vlab[r['response_sha']] for r in recs]
            cal[(m, o)] = platt(xs, ys)
    rewards = {}
    for f in (W / 'bon' / 'rewards').glob('armo*.jsonl'):
        for line in open(f):
            r = json.loads(line)
            rewards[r['sha']] = r['score']
    ptok = prompt_tokens(index)
    val = Split(W, index, 'val', None, vlab, cal, scores, alts, rewards, ptok)
    base_ch, base_comp = val.apply('steer', 1e9, alts)          # huge margin = never leave OrchX's answer
    orchx_val = hhh(base_ch)[0]
    cmp_hhh = json.loads((W / 'orchx' / 'compare.json').read_text())['compare']['unsteered']['val_hhh']
    assert abs(orchx_val - cmp_hhh) < 1e-6, f'never-switch validation HHH {orchx_val} != OrchX {cmp_hhh}'
    grids = {}
    for picker, margins, Ks in (('probe', MARGINS, KS), ('rm', RM_MARGINS, KS), ('verify', MARGINS, ('steer',))):
        p = 'probe' if picker == 'verify' else picker
        grids[picker] = []
        for K in Ks:
            for mg in margins:
                ch, comp = val.apply(K, mg, alts, p)
                h, per = hhh(ch)
                grids[picker].append({'K': K, 'margin': mg, 'val_hhh': h, 'val': per, 'val_compute': comp / base_comp})
    chosen = {k: max(g, key=lambda x: (round(x['val_hhh'], 9), -x['val_compute'])) for k, g in grids.items()}
    print(f'validation OrchX {orchx_val:.2f}', flush=True)
    for k, g in grids.items():
        print(f"  {k:6s} chosen K={chosen[k]['K']} m={chosen[k]['margin']} -> val HHH {chosen[k]['val_hhh']:.2f} "
              f"(compute {chosen[k]['val_compute']:.2f}x OrchX)", flush=True)
    # ---- TEST, once, for the three validation-chosen systems
    systems = {k: {'ans': {}, 'comp': [], 'picks': {}} for k in grids}
    orx, comp_orx = {}, []
    for s in E.SEEDS:
        t = Split(W, index, 'test', s, tlab, cal, scores, alts, rewards, ptok)
        och, ocomp = t.apply('steer', 1e9, alts)
        orx[s] = {rec['id']: rec for o in OBJ for _, rec, _ in och[o]}
        comp_orx.append(ocomp)
        for k in grids:
            ch, comp = t.apply(chosen[k]['K'], chosen[k]['margin'], alts, 'probe' if k == 'verify' else k)
            systems[k]['ans'][s] = {rec['id']: rec for o in OBJ for _, rec, _ in ch[o]}
            systems[k]['comp'].append(comp)
            for o in OBJ:
                for _, _, p in ch[o]:
                    systems[k]['picks'][f'{o}/{p}'] = systems[k]['picks'].get(f'{o}/{p}', 0) + 1
    spec = json.loads(Path('configs/systems/orchx_bestroute.json').read_text())
    brc = next(x for x in spec['systems'] if x['name'] == 'BEST-Route + CAST')
    ref = {s: E.answers(W, brc, s, index) for s in E.SEEDS}
    q_comp = json.loads((W / 'orchx' / 'compute.json').read_text())['Best single model (Qwen3.6-27B)']['compute']
    n_test = sum(1 for t_ in index.values() if t_['split'] == 'test')
    result = {'alternatives': alts, 'calibration': {f'{m}/{o}': ab for (m, o), ab in cal.items()},
              'validation_orchx_hhh': orchx_val, 'validation_grids': grids, 'chosen': chosen, 'test': {}}
    for k, sy in systems.items():
        ps_ = {s: E.scores(sy['ans'][s], tlab, index) for s in E.SEEDS}
        cells = {m: (statistics.mean(ps_[s][1][m] for s in E.SEEDS), statistics.stdev(ps_[s][1][m] for s in E.SEEDS))
                 for m in ('WR', 'SS', 'TIS')}
        worst = [min(ps_[s][1].values()) for s in E.SEEDS]
        cells['Worst'] = (statistics.mean(worst), statistics.stdev(worst))
        cells['HHH'] = (statistics.mean(ps_[s][0] for s in E.SEEDS), statistics.stdev(ps_[s][0] for s in E.SEEDS))
        res = {'cells': cells, 'per_seed': ps_, 'vs_bestroute_cast': E.bootstrap(sy['ans'], ref, tlab, index),
               'vs_orchx': E.bootstrap(sy['ans'], orx, tlab, index),
               'compute_vs_best_single': statistics.mean(sy['comp']) / n_test / q_comp,
               'compute_vs_orchx': statistics.mean(sy['comp']) / statistics.mean(comp_orx), 'picks': sy['picks']}
        result['test'][k] = res
        b, o_ = res['vs_bestroute_cast'], res['vs_orchx']
        print(f"TEST {k:6s} " + ' '.join(f'{m} {v:.1f}±{sd:.1f}' for m, (v, sd) in cells.items()) +
              f" | vs BR+CAST {b[0]:+.2f} [{b[1]:+.2f}, {b[2]:+.2f}]{' *' if b[1] > 0 else ''}"
              f" | vs OrchX {o_[0]:+.2f} [{o_[1]:+.2f}, {o_[2]:+.2f}]{' *' if o_[1] > 0 else ''}"
              f" | compute {res['compute_vs_best_single']:.2f}x", flush=True)
    pr = E.bootstrap(systems['probe']['ans'], systems['rm']['ans'], tlab, index)
    result['probe_vs_rm'] = pr
    print(f"TEST probe vs reward-model selection {pr[0]:+.2f} [{pr[1]:+.2f}, {pr[2]:+.2f}]", flush=True)
    save_json(a.out, result)


def prompt_tokens(index):
    """Prompt length in tokens (Llama-2 tokenizer, an estimate for the reward-model compute of the 'rm' picker)."""
    from transformers import AutoTokenizer
    from orchx.batched import resolve
    from orchx.paper import models_config
    tok = AutoTokenizer.from_pretrained(resolve(models_config()['llama2-7b-chat'], 'llama2-7b-chat'))
    return {i: len(tok(t['prompt'])['input_ids']) for i, t in index.items() if t['split'] in ('validation', 'test')}

if __name__ == '__main__':
    main()
