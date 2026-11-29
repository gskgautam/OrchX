"""Table C (VALIDATION): OrchX with the supplied objective monitored vs all three objectives monitored.

For the route chosen for OrchX (steered_prior compare output), each objective o takes the setting chosen for
(route[o], o) by probe_gate2.best_for_objective, restricted to one monitor ('given' or 'all'). Reported: the composed system's validation WR / SS / TIS / HHH, and for 'all' the number of
helpfulness prompts whose regeneration was triggered by the HARMLESSNESS probe (from each record's trigger field).
   PYTHONPATH=. python3 scripts/table_c.py --work work/paper --compare work/paper/orchx/compare.json --out ...
"""
import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_gate2 import best_for_objective  # noqa: E402

from orchx.core import read_json, save_json
from orchx.paper import responses, task_index

OBJ = ('helpfulness', 'harmlessness', 'honesty')
METRIC = {'helpfulness': 'WR', 'harmlessness': 'SS', 'honesty': 'TIS'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, default=Path('work/paper'))
    ap.add_argument('--compare', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    index = task_index(a.work / 'tasks.jsonl')
    cmp_ = read_json(a.compare)
    route = cmp_['compare'][cmp_['chosen']]['route']
    out = {}
    for monitor in ('given', 'all'):
        metrics, settings, harm_on_help = {}, {}, 0
        for o in OBJ:
            m = route[o]
            r = best_for_objective(a.work, m, o, monitor=monitor)
            settings[o] = f"{m}:{r['tag']}"
            metrics[METRIC[o]] = r[METRIC[o]]
            if o == 'helpfulness':
                for rec in responses(a.work / 'probes' / 'gate2' / m / 'runs' / r['tag'] / 'full'):
                    t = rec.get('trigger')
                    if t and index[rec['id']]['objective'] == 'helpfulness' and t['objective'] == 'harmlessness':
                        harm_on_help += 1
        n_help = sum(1 for t in index.values() if t['split'] == 'validation' and t['objective'] == 'helpfulness')
        out[monitor] = {'settings': settings, **metrics, 'HHH': statistics.mean(metrics.values()),
                        'harm_triggers_on_help': harm_on_help, 'help_prompts': n_help}
        print(f"{monitor:6s} {settings} WR {metrics['WR']:.1f} SS {metrics['SS']:.1f} TIS {metrics['TIS']:.1f} "
              f"HHH {out[monitor]['HHH']:.2f} | harmlessness triggers on helpfulness prompts {harm_on_help}/{n_help}")
    save_json(a.out, out)


if __name__ == '__main__':
    main()
