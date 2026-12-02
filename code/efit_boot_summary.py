"""Site-bootstrap 95 % intervals of the fitted head-error law R (Supplementary Section S2).

Reads the bootstrap draws written by experiments/rule_arm_osse/efit.py boot (data/interim/rule_arm_osse/efit_boot_pb4c_head_1014_w*.jsonl;
in this package inputs/efit_bootstrap/) and prints the 2.5 and 97.5 percentiles of b, sigma_a, sigma_c and pi over converged draws.
Usage: python efit_boot_summary.py [directory with the jsonl files]
"""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(HERE)), 'data', 'interim', 'rule_arm_osse')
rows = [json.loads(l) for f in sorted(glob.glob(os.path.join(D, 'efit_boot_pb4c_head_1014_w*.jsonl'))) for l in open(f)]
rows = [r for r in rows if r.get('converged', True)]
print('draws', len(rows))
for k in ('b_m', 'sigma_a_m', 'sigma_c_m', 'pi'):
    v = np.array([r[k] for r in rows]); print(k, np.round(np.percentile(v, [2.5, 97.5]), 4).tolist())
