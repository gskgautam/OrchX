"""Paired bootstrap for the objective-aware routers (fairness control) with the common evaluator (orchx_eval).

Writes, per router and seed, a whole-system answer file (the base test answer of the model the router chose for each
prompt, from baselines/routing_objective.json 'choices'; BEST-Route + objective: the selected best-of-n sample from
baselines/best_route_objective.json), then evaluates them against OrchX and against task-level orchestration with the
same 2,000-rep paired bootstrap (prompts resampled within objective, seed-averaged) as every other comparison.
   PYTHONPATH=. python3 scripts/routing_objective_eval.py --work work/paper --spec configs/systems/orchx_tlorch.json
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from orchx.paper import responses                     # noqa: E402
from orchx import best_route as br                    # noqa: E402

SEEDS = (42, 123, 2025)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, default=Path('work/paper'))
    ap.add_argument('--spec', type=Path, default=Path('configs/systems/orchx_tlorch.json'))
    ap.add_argument('--out-dir', type=Path, default=Path('work/paper/baselines/routing_objective_sys'))
    args = ap.parse_args()
    base = json.loads(args.spec.read_text())
    keep = {s['name']: s for s in base['systems']}
    systems = [keep['Best single model (Qwen3.6-27B)'], keep['Task-level orchestration']]
    ro = json.loads((args.work / 'baselines' / 'routing_objective.json').read_text())
    cache = {}

    def base_answers(model, seed):
        if (model, seed) not in cache:
            cache[(model, seed)] = {r['id']: r for r in responses(args.work / 'test' / f's{seed}' / model)}
        return cache[(model, seed)]

    def write(name, recs_by_seed):
        d = args.out_dir / name.replace(' ', '_').replace('(', '').replace(')', '').replace('+', 'plus')
        for seed, recs in recs_by_seed.items():
            (d / f's{seed}').mkdir(parents=True, exist_ok=True)
            with open(d / f's{seed}' / 'system.jsonl', 'w') as f:
                for r in recs:
                    f.write(json.dumps(r) + '\n')
        systems.append({'name': name, 'system_jsonl': str(d / 's{seed}' / 'system.jsonl')})

    for name, per_seed in ro['choices'].items():
        if not name.endswith('+ objective'):
            continue
        write(name, {int(s): [base_answers(m, int(s))[i] for i, m in ch.items()] for s, ch in per_seed.items()})
    bro = args.work / 'baselines' / 'best_route_objective.json'
    if bro.exists() and 'test' in json.loads(bro.read_text()):
        sel = json.loads(bro.read_text())
        recs = {}
        for seed in SEEDS:
            pool = br.pool(args.work, 'test', seed)
            by_sha = {c['sha']: c for cs in pool.values() for m in cs for c in cs[m]}
            out = []
            for i, r in sel[str(seed)]['routes'].items():
                rec = json.loads(open(by_sha[r['sha']]['file']).read()) if by_sha[r['sha']]['file'].endswith('.json') else None
                if rec is None:   # candidates live in jsonl run files: find the record by sha
                    for x in responses(Path(by_sha[r['sha']]['file']).parent):
                        if x['response_sha'] == r['sha']:
                            rec = x
                            break
                out.append(rec)
            recs[seed] = out
        write('BEST-Route + objective', recs)
    systems.append(keep['OrchX'])
    for ref in ('OrchX', 'Task-level orchestration'):
        spec = args.out_dir / f'spec_vs_{ref.split()[0].lower()}.json'
        spec.parent.mkdir(parents=True, exist_ok=True)
        spec.write_text(json.dumps({'reference': ref, 'systems': systems}, indent=1))
        print(f'\n=== reference: {ref}', flush=True)
        subprocess.run([sys.executable, 'scripts/orchx_eval.py', 'eval', '--work', str(args.work), '--systems', str(spec),
                        '--out', str(args.work / 'baselines' / f'routing_objective_vs_{ref.split()[0].lower()}.json')], check=True)


if __name__ == '__main__':
    main()
