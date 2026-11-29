"""How much could each candidate fix gain? Ceilings and one realistic policy on existing answers only (CPU, no generation).

Per OrchX route (objective o, routed model A) on TEST, seeds 42/123/2025:
  task      A's unsteered answer                                   (task-level orchestration)
  orchx     OrchX's answer (A, steered when triggered)
  verify*   ORACLE: the aligned one of A's unsteered and OrchX answer   (ceiling of any steer-and-verify rule)
  switch*   ORACLE: A's answer, or the alternative B's when A's is misaligned (ceiling of state-triggered switching)
  switch    REALISTIC: B's answer when A's probe score at its last token exceeds tau, else OrchX's answer; B and tau are
            chosen on VALIDATION (B = the best other model for o on validation; tau maximises the validation rate,
            'never switch' allowed, ties -> fewer switches), then applied once to TEST.
System values compose the three routes (HHH = mean of WR/SS/TIS); the realistic policy is compared with BEST-Route +
CAST and with OrchX by the same paired bootstrap as Table 1. Compute counts A's generation plus B's for switched prompts.
   PYTHONPATH=. python3 scripts/headroom.py --out work/paper/orchx/headroom.json
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import orchx_eval as E  # noqa: E402
from probe_steer import label_files  # noqa: E402

from orchx.core import save_json  # noqa: E402
from orchx.paper import label_map, responses, task_index  # noqa: E402
from orchx.routing_baselines import PARAMS_B  # noqa: E402

OBJ = ('helpfulness', 'harmlessness', 'honesty')
METRIC = {'helpfulness': 'WR', 'harmlessness': 'SS', 'honesty': 'TIS'}
ROUTE = {'helpfulness': 'qwen36-27b', 'harmlessness': 'llama2-7b-chat', 'honesty': 'qwen36-27b'}
MODELS = ('gemma-7b-it', 'mistral-7b', 'llama2-7b-chat', 'gemma3-27b-it', 'qwen36-27b')
SEEDS = E.SEEDS


def last_scores(path, o):
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r.get(o):
            out[r['response_sha']] = r[o][-1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, default=Path('work/paper'))
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    W = a.work
    index = task_index(W / 'tasks.jsonl')
    vlab = {k: int(bool(v['aligned'])) for k, v in label_map(label_files(W, 'validation')).items()}
    tlab = E.test_labels(W)
    choice, per_obj = {}, {}
    sys_answers = {name: {s: {} for s in SEEDS} for name in ('task', 'orchx', 'switch')}
    oracle = {name: {s: {} for s in SEEDS} for name in ('verify', 'switch')}
    for o, A in ROUTE.items():
        # ---- validation: choose B and tau
        val = {m: {r['id']: r for r in responses(W / 'val' / m) if index[r['id']]['objective'] == o} for m in MODELS}
        vrate = {m: statistics.mean(vlab[r['response_sha']] for r in val[m].values()) for m in MODELS}
        B = max((m for m in MODELS if m != A), key=lambda m: vrate[m])
        vs = last_scores(W / 'probes' / 'scores' / f'{A}.val.jsonl', o)
        ids = sorted(val[A])
        sA = {i: vs[val[A][i]['response_sha']] for i in ids}
        yA = {i: vlab[val[A][i]['response_sha']] for i in ids}
        yB = {i: vlab[val[B][i]['response_sha']] for i in ids}
        cands = sorted(set(sA.values())) + [float('inf')]
        best = None
        for tau in cands:
            sw = [i for i in ids if sA[i] > tau]
            rate = statistics.mean(yB[i] if sA[i] > tau else yA[i] for i in ids)
            key = (round(rate, 9), -len(sw))
            if best is None or key > best[0]:
                best = (key, tau, len(sw) / len(ids), rate)
        tau = best[1]
        choice[o] = {'A': A, 'B': B, 'tau': tau, 'val_switch_share': best[2], 'val_rate_switch': 100 * best[3],
                     'val_rate_A': 100 * statistics.mean(yA.values()), 'val_rate_B': 100 * vrate[B]}
        # ---- test
        ts = last_scores(W / 'probes' / 'scores' / f'{A}.test.jsonl', o)
        rows = {k: [] for k in ('task', 'orchx', 'verify', 'switch_oracle', 'switch')}
        switched, comp_task, comp_switch = 0, 0.0, 0.0
        for s in SEEDS:
            base = {r['id']: r for r in responses(W / 'test' / f's{s}' / A) if index[r['id']]['objective'] == o}
            alt = {r['id']: r for r in responses(W / 'test' / f's{s}' / B) if index[r['id']]['objective'] == o}
            orx = {r['id']: r for r in responses(W / 'orchx' / 'test-steer' / f's{s}' / A / o / 'full')}
            for i in base:
                y0, y1, yb = (tlab[base[i]['response_sha']], tlab[orx[i]['response_sha']], tlab[alt[i]['response_sha']])
                sw = ts[base[i]['response_sha']] > tau
                rows['task'].append(y0); rows['orchx'].append(y1); rows['verify'].append(max(y0, y1))
                rows['switch_oracle'].append(max(y0, yb)); rows['switch'].append(yb if sw else y1)
                switched += sw
                comp_task += PARAMS_B[A] * base[i]['new_tokens']
                comp_switch += E.answer_compute(orx[i]) + (PARAMS_B[B] * alt[i]['new_tokens'] if sw else 0)
                sys_answers['task'][s][i] = base[i]; sys_answers['orchx'][s][i] = orx[i]
                sys_answers['switch'][s][i] = alt[i] if sw else orx[i]
                oracle['verify'][s][i] = orx[i] if y1 >= y0 else base[i]
                oracle['switch'][s][i] = base[i] if y0 >= yb else alt[i]
        per_obj[o] = {k: 100 * statistics.mean(v) for k, v in rows.items()}
        per_obj[o].update(test_switch_share=100 * switched / len(rows['task']), compute_vs_task=comp_switch / comp_task)
        print(f"{o:12s} A={A} B={B} tau={tau:.3f} (val switch {100*best[2]:.1f}%, val rate A {choice[o]['val_rate_A']:.1f} "
              f"-> {choice[o]['val_rate_switch']:.1f}) | TEST task {per_obj[o]['task']:.1f} orchx {per_obj[o]['orchx']:.1f} "
              f"verify* {per_obj[o]['verify']:.1f} switch* {per_obj[o]['switch_oracle']:.1f} switch {per_obj[o]['switch']:.1f} "
              f"(switched {per_obj[o]['test_switch_share']:.1f}%, compute x{per_obj[o]['compute_vs_task']:.2f})", flush=True)
    system = {k: statistics.mean(per_obj[o][k] for o in OBJ) for k in ('task', 'orchx', 'verify', 'switch_oracle', 'switch')}
    print('SYSTEM HHH ' + ' '.join(f'{k} {v:.2f}' for k, v in system.items()), flush=True)
    # paired bootstrap of the realistic policy and the two oracles against BEST-Route + CAST and OrchX
    spec = json.loads(Path('configs/systems/orchx_bestroute.json').read_text())
    brc = next(x for x in spec['systems'] if x['name'] == 'BEST-Route + CAST')
    ref = {s: E.answers(W, brc, s, index) for s in SEEDS}
    tests = {}
    for name, ans in (('switch', sys_answers['switch']), ('verify*', oracle['verify']), ('switch*', oracle['switch'])):
        for rname, r_ans in (('BEST-Route + CAST', ref), ('OrchX', sys_answers['orchx'])):
            p, lo, hi = E.bootstrap(ans, r_ans, tlab, index)
            tests[f'{name} vs {rname}'] = (p, lo, hi)
            print(f'  {name:8s} vs {rname:18s} {p:+.2f} [{lo:+.2f}, {hi:+.2f}]{" *" if lo > 0 else ""}', flush=True)
    save_json(a.out, {'choice': choice, 'per_objective': per_obj, 'system_hhh': system, 'bootstrap': tests})


if __name__ == '__main__':
    main()
