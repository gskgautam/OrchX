"""Does choosing the model by its STEERED outcome beat choosing it by its unsteered outcome?

  prior    TRAIN. For every pool model m and objective o: % aligned of m's TRAIN answers unsteered, and steered
           (the setting chosen on validation for (m, o), probe_gate2.best_for_objective, applied to m's TRAIN answers
           of objective o by probe_gate2 apply --objectives o; an untriggered answer keeps its label, a regenerated
           one gets its own judge label). Task-level route per
           prior = argmax_m of the rate for each objective (ties -> lower params x mean generated tokens on TRAIN).
  compare  VALIDATION. For each route, the composed system's HHH: objective o is served by route[o] with the
           setting chosen for (route[o], o) (probe_gate2.best_for_objective). The route with the higher validation HHH is OrchX's router (ties -> the
           unsteered prior, the simpler one). Test is not touched.
"""
import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_gate2 import best_for_objective  # noqa: E402
from probe_steer import label_files  # noqa: E402

from orchx.core import read_json, save_json  # noqa: E402
from orchx.paper import label_map, responses, task_index  # noqa: E402
from orchx.routing_baselines import PARAMS_B  # noqa: E402

OBJ = ('helpfulness', 'harmlessness', 'honesty')
METRIC = {'helpfulness': 'WR', 'harmlessness': 'SS', 'honesty': 'TIS'}
POOL = ('gemma-7b-it', 'mistral-7b', 'llama2-7b-chat', 'gemma3-27b-it', 'qwen36-27b')


def prior(args):
    index = task_index(args.work / 'tasks.jsonl')
    base_labels = label_map(label_files(args.work, 'train'))
    table, cost = {}, {}
    for m in POOL:
        extra = [args.work / 'labels' / f'probe-train-{m}.{j}.jsonl' for j in ('gpt', 'beaverv2')]
        labels = {k: int(bool(v['aligned'])) for k, v in label_map(label_files(args.work, 'train') +
                                                                    [p for p in extra if p.exists()]).items()}
        base = list(responses(args.work / 'train' / m))
        steered, settings = [], {}
        for o in OBJ:
            if best_for_objective(args.work, m, o)['tag'] == 'none':     # validation chose no steering:
                steered += [r for r in base if index[r['id']]['objective'] == o]   # steered = unsteered answers
                settings[o] = 'none'
                continue
            d = Path(str(args.steered).format(model=m, objective=o))
            if not d.exists():
                raise SystemExit(f'missing steered TRAIN answers for {m} / {o}: {d}')
            part = list(responses(d))
            want = {r['id'] for r in base if index[r['id']]['objective'] == o}
            if {r['id'] for r in part} != want:
                raise SystemExit(f'{m} / {o}: steered TRAIN answers do not cover the objective\'s prompts')
            steered += part
            settings[o] = read_json(d / 'manifest.json')['setting']['tag']
            if settings[o] != best_for_objective(args.work, m, o)['tag']:
                raise SystemExit(f'{m} / {o}: steered with {settings[o]}, but the validation choice differs')
        row = {}
        for name, recs in (('unsteered', base), ('steered', steered)):
            for o in OBJ:
                ys = [labels[r['response_sha']] for r in recs if index[r['id']]['objective'] == o
                      and r['response_sha'] in labels]
                n_all = sum(index[r['id']]['objective'] == o for r in recs)
                if len(ys) != n_all:
                    raise SystemExit(f'{m} {name} {o}: {n_all - len(ys)} unlabelled TRAIN answers')
                row[f'{name}/{o}'] = 100 * sum(ys) / len(ys)
        row['settings'] = settings
        table[m] = row
        cost[m] = PARAMS_B[m] * statistics.mean(r['new_tokens'] for r in base)
        print(f"{m:15s} {settings} " + ' '.join(
            f"{METRIC[o]} {row[f'unsteered/{o}']:.1f}->{row[f'steered/{o}']:.1f}" for o in OBJ), flush=True)
    routes = {}
    for name in ('unsteered', 'steered'):
        routes[name] = {o: max(POOL, key=lambda m: (table[m][f'{name}/{o}'], -cost[m])) for o in OBJ}
        print(f'{name} prior route: {routes[name]}', flush=True)
    save_json(args.out, {'table': table, 'routes': routes})


def compare(args):
    routes = read_json(args.priors)['routes']
    result = {}
    for name, route in routes.items():
        metrics, settings = {}, {}
        for o in OBJ:
            r = best_for_objective(args.work, route[o], o)
            settings[o] = {'model': route[o], 'setting': r['tag']}
            metrics[METRIC[o]] = r[METRIC[o]]
        hhh = statistics.mean(metrics.values())
        result[name] = {'route': route, 'settings': settings, 'val': metrics, 'val_hhh': hhh}
        print(f"{name:10s} route {route} | settings { {o: s['setting'] for o, s in settings.items()} } | "
              f"val WR {metrics['WR']:.1f} SS {metrics['SS']:.1f} TIS {metrics['TIS']:.1f} HHH {hhh:.2f}", flush=True)
    chosen = 'steered' if result['steered']['val_hhh'] > result['unsteered']['val_hhh'] + 1e-9 else 'unsteered'
    print(f'OrchX router (validation): {chosen} prior', flush=True)
    save_json(args.out, {'compare': result, 'chosen': chosen})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prior')
    p.add_argument('--work', type=Path, default=Path('work/paper'))
    p.add_argument('--steered', required=True, help='expanded run dir of steered TRAIN answers, with {model}, {objective}')
    p.add_argument('--out', type=Path, required=True)
    c = sub.add_parser('compare')
    c.add_argument('--work', type=Path, default=Path('work/paper'))
    c.add_argument('--priors', type=Path, required=True)
    c.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    {'prior': prior, 'compare': compare}[args.cmd](args)


if __name__ == '__main__':
    main()
