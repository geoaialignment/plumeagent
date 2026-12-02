"""Stage 1 §5 site-cluster bootstrap intervals for the membership comparisons: B, later A, and both temporal-split arrangements (all
validation heads and common facilities) (reviews S7-3, Codex-S3 R02, S8: no cluster-count cut-off decides whether an interval is
given). Each interval carries its cluster count. field2007_cluster_bootstrap (p. 387) found the cluster bootstrap underestimates
variance in balanced simulated designs at g = 5 and 15; it does not treat percentile intervals or unbalanced clusters, so the coverage
of these few-cluster intervals is unvalidated and they may be too narrow. The statistic is head-weighted (as the §5 Brier endpoint).
Per-head losses use the per-head mean predicted probabilities stored by oof_validation.score(): in oof_validation.json for B and
later A (mean over 20 repetitions) and in oof_validation2.json for the temporal split (mean over 10 repetitions), so the point
difference can differ slightly from the reported mean of repetition-level differences. Sites are resampled with replacement
(unbalanced extension of Field & Welsh Corollary 4, as in §3); percentile interval; B = 5,000 and the seed are C.
Usage: envs/mapl/bin/python experiments/stage1/oof_intervals.py -> research/stage1/20261103/oof_intervals.json
"""
import json, os
from math import comb
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OD = os.path.join(ROOT, 'research', 'stage1', '20261103')


def site_boot(heads, nboot=5000, seed=20261108):
    sites = sorted({h['site'] for h in heads})
    L = {s: np.array([(h['p_fitted'] - h['inside']) ** 2 - (h['p_twin'] - h['inside']) ** 2 for h in heads if h['site'] == s])
         for s in sites}
    point = float(np.concatenate(list(L.values())).mean())
    rng = np.random.default_rng(seed); bs = []
    for _ in range(nboot):
        pick = rng.integers(0, len(sites), len(sites))
        bs.append(np.concatenate([L[sites[i]] for i in pick]).mean())
    return {'n_clusters': len(sites), 'n_heads': len(heads), 'n_distinct_resamples': comb(2 * len(sites) - 1, len(sites)),
            'diff_fitted_minus_twin_from_mean_p': point,
            'ci95_percentile': np.percentile(bs, [2.5, 97.5]).tolist(), 'n_boot': nboot,
            'per_site_mean_diff': {s: float(v.mean()) for s, v in L.items()}}


def main():
    V = json.load(open(os.path.join(OD, 'oof_validation.json')))
    out = {'forward_A_to_B': site_boot(V['forward_A_to_B']['heads']), 'later_A': site_boot(V['later_A']['heads'])}
    W = json.load(open(os.path.join(OD, 'oof_validation2.json')))['temporal_split_50_50']['arrangements']
    for arr, r in W.items():
        out[f'temporal_{arr}'] = site_boot(r['validation']['heads'])
        out[f'temporal_{arr}_common_facilities'] = site_boot(r['validation_common_facilities']['heads'])
    out['seed_check_later_A_seed_20261109'] = site_boot(V['later_A']['heads'], seed=20261109)['ci95_percentile']
    json.dump(out, open(os.path.join(OD, 'oof_intervals.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
