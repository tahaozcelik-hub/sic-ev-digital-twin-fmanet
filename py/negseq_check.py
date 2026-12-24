"""Is on-resistance aging of single legs visible to production sensors through
the negative-sequence component of the controller voltage references?
Dedicated indicator |v_neg| / |i_pos| from the fast window (tier M), compared
between healthy and aging scenarios. Writes results/tables/negseq_check.json."""
import json, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fm

A = np.exp(2j * np.pi / 3)


def sequences(x3, f, t):
    v = (x3[0] + A * x3[1] + A * A * x3[2]) * 2 / 3
    B = np.stack([np.exp(2j * np.pi * f * t), np.exp(-2j * np.pi * f * t), np.ones_like(t)], 1)
    return np.linalg.lstsq(B, v, rcond=None)[0]


if __name__ == '__main__':
    man = fm.manifest(); out = {}
    for s in sys.argv[1:] or ['dev', 'blind']:
        d = fm.load_set('base', s); m = man.loc[d['ids']]; F = d['fast']; t = np.arange(F.shape[2]) / 30e3
        x = np.empty(len(m)); vn = np.empty(len(m))
        for k in range(len(m)):
            f = m.rpm.values[k] * 6 / 60
            ci = sequences(F[k, 0:3], f, t); cv = sequences(F[k, 3:6], f, t)
            vn[k] = abs(cv[1]); x[k] = vn[k] / max(abs(ci[0]), 1.0)
        lab = m.label.values; h = lab == 'healthy'; r = lab == 'rds_aging'
        age = m[['rds_scale_A', 'rds_scale_B', 'rds_scale_C']].values / m[['rds_base_A', 'rds_base_B', 'rds_base_C']].values   # aging multiplier per leg
        nleg = (age > 1.001).sum(1); part = r & (nleg < 3); delta = age.max(1) - 1
        auc = lambda pos: float(roc_auc_score(np.r_[np.zeros(h.sum()), np.ones(pos.sum())], np.r_[x[h], x[pos]]))
        out[s] = dict(n_healthy=int(h.sum()), n_aging=int(r.sum()), n_aging_1or2_legs=int(part.sum()),
                      v_neg_V_healthy_median=float(np.median(vn[h])), v_neg_V_healthy_p95=float(np.quantile(vn[h], .95)),
                      v_neg_V_aging_1or2_median=float(np.median(vn[part])), auc_all=auc(r), auc_1or2_legs=auc(part),
                      auc_1or2_legs_delta_ge_0p3=auc(part & (delta >= 0.3)))
    p = os.path.join(fm.ROOT, 'results', 'tables', 'negseq_check.json'); json.dump(out, open(p, 'w'), indent=1); print(json.dumps(out, indent=1))
