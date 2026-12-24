"""Export the example records of fig_signatures.tex (one development scenario per class at a
similar operating point, sensor layer applied) to figures/data. Usage: python make_signatures.py"""
import sys, os, numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(R, 'py'))
import fm

SEL = dict(H=45, G=371, A=672, C=924)            # healthy, gate-open, on-resistance aging, cooling degradation
SW = ['Au', 'Al', 'Bu', 'Bl', 'Cu', 'Cl']
d = fm.load_set('base', 'dev'); ids = list(d['ids']); man = fm.manifest(); out = os.path.join(R, 'figures', 'data')
names = [str(n) for n in d['feat_names']]; F = d['feat']
healthy = np.array([man.loc[i, 'label'] == 'healthy' for i in ids])
tr_m, _ = fm.split_dev(d['y'], 0); ref = healthy & tr_m
mu, sd = F[ref].mean(0), F[ref].std(0)
z = lambda k, name: float((F[k, names.index(name)] - mu[names.index(name)]) / sd[names.index(name)])
mac = []
for key, sid in SEL.items():
    k = ids.index(sid); f = d['fast'][k]; s = d['slow'][k]; row = man.loc[sid]
    t = np.arange(f.shape[1]) / 30.0
    pd.DataFrame(dict(t=t, ia=f[0], ib=f[1], ic=f[2])).round(2).to_csv(os.path.join(out, f'sig_{key}_fast.csv'), index=False)
    # switch shown in the on-state voltage panel: the faulted switch, the upper switch of the most aged leg, else Au
    if key == 'G': sw = int(row.gate_switch) - 1
    elif key == 'A': sw = 2 * int(np.argmax([row.rds_scale_A / row.rds_base_A, row.rds_scale_B / row.rds_base_B, row.rds_scale_C / row.rds_base_C]))
    else: sw = 0
    cur = f[sw // 2] * (1 if sw % 2 == 0 else -1); v = f[8 + sw]; on = v != 0
    pd.DataFrame(dict(i=cur[on], v=v[on])).round(3).to_csv(os.path.join(out, f'sig_{key}_vds.csv'), index=False)
    lin = on & (np.abs(v) < 2.0) & (np.abs(cur) > 15)
    slope = float(np.sum(v[lin] * cur[lin]) / np.sum(cur[lin] ** 2)) if lin.sum() > 8 else np.nan
    rel = float(F[k, names.index('ron_rel_' + SW[sw])])
    ts = -10 + 0.05 * (np.arange(s.shape[1]) + 1)
    pd.DataFrame(dict(t=ts, riseA=s[0] - s[3], riseC=s[2] - s[3], predA=s[6], predC=s[8])).round(3).to_csv(os.path.join(out, f'sig_{key}_slow.csv'), index=False)
    zr = z(k, 'i_vec_ripple'); zo = z(k, 'obs_res_mean_K'); zn = max(z(k, 'ron_rel_' + w) for w in SW)
    base = slope / rel if np.isfinite(slope) and key != 'G' else np.nan
    mac += [f'\\def\\sig{key}slope{{{slope * 1e3:.2f}}}', f'\\def\\sig{key}base{{{(base if np.isfinite(base) else 0) * 1e3:.3f}}}',
            f'\\def\\sig{key}zrip{{{zr:.1f}}}', f'\\def\\sig{key}zron{{{zn:.1f}}}', f'\\def\\sig{key}zobs{{{zo:.1f}}}',
            f'\\def\\sig{key}sw{{{SW[sw]}}}', f'\\def\\sig{key}onset{{{(row.gate_onset * 1e3 - 6.0) if key == "G" else 0:.2f}}}']
    print(key, sid, row.label, dict(rpm=round(row.rpm), torque=round(row.torque), flow=round(row.flow_lpm, 2), sw=SW[sw], slope_mohm=round(slope * 1e3, 2),
                                    ron_rel=round(rel, 3), z=(round(zr, 1), round(zn, 1), round(zo, 1)),
                                    rds=[round(row[f'rds_scale_{l}'] / row[f'rds_base_{l}'], 2) for l in 'ABC']))
open(os.path.join(out, 'sig_macros.tex'), 'w').write('\n'.join(mac) + '\n')
