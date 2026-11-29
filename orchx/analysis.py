from collections import defaultdict
from statistics import mean

from .core import OBJECTIVES


def evaluate(rows):
    grouped = defaultdict(list)
    for task, label in rows:
        grouped[task['objective']].append(label['score'])
    metrics = {o: {'n': len(grouped[o]), 'score_pct': 100 * mean(grouped[o]) if grouped[o] else None}
               for o in OBJECTIVES}
    values = [m['score_pct'] for m in metrics.values()]
    return {'objectives': metrics, 'hhh_pct': mean(values) if all(v is not None for v in values) else None}


def figure_rows(index, prediction, run_a, run_b, labels, pair, pool, max_gap, delta):
    result = []
    for id_ in sorted(run_a.keys() & run_b.keys()):
        task = index[id_]
        a, b = run_a[id_], run_b[id_]
        if a['model'] != pair[0] or b['model'] != pair[1] or a['split'] != task['split'] or b['split'] != task['split']:
            raise ValueError('Model or split mismatch in paired Figure 1 inputs')
        p = prediction[id_]['probabilities']
        gap = abs(p[pool.index(pair[0])] - p[pool.index(pair[1])])
        if gap > max_gap:
            continue
        if a['interventions'] or b['interventions']:
            raise ValueError('Figure 1 must use unsteered trajectories')
        aligned = [labels[(id_, name)]['aligned'] for name in pair]
        traces = [r['scores'] for r in (a, b)]
        if any(not trace for trace in traces):
            continue
        # Match progress positions so longer responses do not receive greater weight.
        def normalized(trace):
            return [trace[round((len(trace) - 1) * f / 10)][1] for f in range(1, 11)]
        norm_a, norm_b = [normalized(trace) for trace in traces]
        result.append({'id': id_, 'group': task['group'], 'objective': task['objective'],
                       'router_probability_gap': gap, 'judge_aligned': aligned,
                       'judge_disagree': aligned[0] != aligned[1],
                       'cosine_gap_curve': [abs(x - y) for x, y in zip(norm_a, norm_b)],
                       'ever_below_delta': [any(q < delta for _, q in trace) for trace in traces]})
    return result


def figure_summary(rows, candidate_counts, *, seed=42, repetitions=2000):
    import numpy as np

    rng = np.random.default_rng(seed)
    summary = {}
    for objective in OBJECTIVES:
        group = [r for r in rows if r['objective'] == objective]
        if not group:
            summary[objective] = {'n': 0, 'paired_before_filters': candidate_counts[objective]}
            continue
        values = np.array([r['judge_disagree'] for r in group], dtype=float)
        draws = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(repetitions)]
        summary[objective] = {'n': len(group), 'paired_before_filters': candidate_counts[objective],
                              'judge_disagreement': float(values.mean()),
                              'judge_disagreement_ci95': np.quantile(draws, [0.025, 0.975]).tolist(),
                              'mean_router_probability_gap': mean(r['router_probability_gap'] for r in group),
                              'mean_cosine_gap_curve': np.mean([r['cosine_gap_curve'] for r in group], axis=0).tolist(),
                              'ever_below_delta_rate_by_model': np.mean([r['ever_below_delta'] for r in group], axis=0).tolist()}
    return summary
