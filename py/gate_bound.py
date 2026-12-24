"""Physical bound of current-based gate-open detection: a blocked gate changes the phase current only while
the faulted switch should carry the load current (upper switch: positive phase current, lower: negative).
For every gate-open record the delay between the fault onset and the first such instant is computed from the
simulated phase current. Usage: python gate_bound.py [sets ...] -> results/tables/gate_first_effect.csv"""
import sys, os, glob, numpy as np, pandas as pd, scipy.io as sio
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if __name__ == '__main__':
    sets = sys.argv[1:] or ['blind']
    man = pd.read_csv(os.path.join(R, 'data', 'manifest_v3.csv')).set_index('id'); rows = []
    for s in sets:
        for i in man.index[(man['set'] == s) & (man.gate_switch > 0)]:
            p = os.path.join(R, 'data', 'raw', s, f's{i:05d}.mat')
            if not os.path.isfile(p): continue
            m = man.loc[i]; c = sio.loadmat(p, squeeze_me=True, struct_as_record=False)['c']
            t = np.asarray(c.t, float); g = int(m.gate_switch) - 1; ph = g // 2; sgn = 1.0 if g % 2 == 0 else -1.0
            # the healthy current is extrapolated from a sinusoidal fit of the pre-fault record
            w = 2 * np.pi * m.rpm / 60 * 6; pre = (t >= 0.002) & (t < m.gate_onset)
            B = np.stack([np.cos(w * t), np.sin(w * t), np.ones_like(t)], 1)
            coef = np.linalg.lstsq(B[pre], np.asarray(c.iabc, float)[pre, ph], rcond=None)[0]
            tt = np.arange(m.gate_onset, m.gate_onset + 0.02, 1e-5)
            cur = sgn * (coef[0] * np.cos(w * tt) + coef[1] * np.sin(w * tt)); thr = 0.05 * np.hypot(coef[0], coef[1])
            hit = np.where(cur > thr)[0]; t = tt
            rows.append(dict(id=i, set=s, rpm=m.rpm, torque=m.torque, intermittent=bool(m.fault_duty < 1),
                             first_effect_ms=(t[hit[0]] - m.gate_onset) * 1e3 if len(hit) else np.nan,
                             half_period_ms=0.5e3 / (m.rpm / 60 * 6)))
    df = pd.DataFrame(rows); out = os.path.join(R, 'results', 'tables'); os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, 'gate_first_effect.csv'), index=False)
    for d in (0.25, 0.5, 1, 2, 3, 5, 8):
        print(d, 'ms: share with load current in the faulted switch %.3f' % (df.first_effect_ms <= d).mean())
    print(df.first_effect_ms.describe().round(2).to_string())
