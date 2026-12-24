"""Data files of the pgfplots figures (figures/data/*.csv), generated from results/tables. Usage: python fig_data.py"""
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, 'results', 'tables'); OUT = os.path.join(ROOT, 'figures', 'data')


def latency():
    lt = pd.read_csv(os.path.join(TAB, 'latency_lat_train2_latency.csv')); vf = pd.read_csv(os.path.join(TAB, 'latency_vds_flag.csv'))
    rows = []
    for d, g in lt.groupby('delay_ms'):
        r = dict(delay=d, bound=round(100 * g.bound_current.mean(), 2))
        for t in 'MS':
            for m in ('fmanet', 'xgb', 'rules', 'concat_matched'):
                x = g[(g.tier == t) & (g.model == m)]
                if len(x): r[f'{t}_{m}'] = round(100 * float(x.detect.iloc[0]), 2)
        f = vf[vf.delay_ms == d]
        if len(f): r['S_flag'] = round(100 * float(f.det_any.iloc[0]), 2)
        rows.append(r)
    df = pd.DataFrame(rows).sort_values('delay'); df.to_csv(os.path.join(OUT, 'latency.csv'), index=False)
    return df



NAMES = [('fmanet', 'FMANet'), ('concat_matched', 'Concat + op. point'), ('concat_plain', 'Concat'), ('reference', 'Reference fusion'),
         ('early', 'Early fusion'), ('late_fusion', 'Late fusion'), ('gmu', 'GMU'), ('film', 'FiLM'), ('mmtm', 'MMTM'), ('lmf', 'Low-rank bilinear'),
         ('xattn', 'Cross-attention'), ('electrical_only', 'Electrical only'), ('thermal_only', 'Thermal only'), ('physics_only', 'Features only (MLP)'),
         ('xgb', 'Boosted trees'), ('rf', 'Random forest'), ('svm', 'SVM'), ('logreg', 'Logistic regr.'), ('knn', 'k-NN'), ('rules', 'Rule chain')]
CONTROLS = [('fmanet_random_proj', 'Random projections'), ('fmanet_no_inter', 'No interactions'), ('fmanet_plus_et', 'Added $e\\odot t$'),
            ('fmanet_zero_cond', 'Gates without op. point'), ('fmanet_no_mask', 'No modality masking'), ('fmanet_no_physics', 'No feature branch')]
CL = ['healthy', 'gate_open', 'rds_aging', 'cooling_degradation']


def models():
    m = pd.read_csv(os.path.join(TAB, 'main_blind.csv')); rows = []
    for k, (mod, lab) in enumerate(NAMES):
        r = dict(row=len(NAMES) - k, model=mod)
        for t in 'MES':
            x = m[(m.model == mod) & (m.tier == t)]
            r[t] = round(100 * float(x.acc_mean.iloc[0]), 2); r[t + '_sd'] = round(100 * float(x.acc_std.iloc[0]), 2)
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'models.csv'), index=False)
    fus = m[m.model.isin([n for n, _ in NAMES[:11]])].groupby('tier').acc_mean.agg(['min', 'max']) * 100
    fus.round(2).to_csv(os.path.join(OUT, 'models_fusion_range.csv'))
    rows = []
    for k, (mod, lab) in enumerate(CONTROLS):
        r = dict(row=len(CONTROLS) - k, model=mod)
        for t in 'MS':
            x = m[(m.model == mod) & (m.tier == t)]
            r[t] = round(-100 * float(x.ref_minus.iloc[0]), 2); r[t + '_lo'] = round(-100 * float(x.ref_minus_hi.iloc[0]), 2); r[t + '_hi'] = round(-100 * float(x.ref_minus_lo.iloc[0]), 2)
        rows.append(r)
    c = pd.DataFrame(rows); c.to_csv(os.path.join(OUT, 'controls.csv'), index=False)
    return c


def confusion():
    rows = []
    for mod in ('fmanet', 'xgb'):
        for t in 'MS':
            cm = pd.read_csv(os.path.join(TAB, f'main_cm_{mod}_{t}_blind.csv'), index_col=0).loc[CL, CL].values.astype(float)
            cm = 100 * cm / cm.sum(1, keepdims=True)
            for i in range(4):
                for j in range(4):
                    rows.append(dict(model=mod, tier=t, true=i, pred=j, pct=round(cm[i, j], 1)))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, 'confusion.csv'), index=False)
    return df


def severity():
    sv = pd.read_csv(os.path.join(TAB, 'main_severity.csv')); rth = lambda q: 0.0700 + 0.0692 * q ** -0.359
    out = {}
    for lab, key in (('rds_aging', 'aging'), ('cooling_degradation', 'cooling')):
        x = sv[sv.label == lab]; rows = []
        for s_, g in x.groupby('severity'):
            r = dict(x=round(100 * s_, 1) if key == 'aging' else round(100 * (rth(s_) / rth(10.0) - 1), 1))
            for t in 'MS':
                for mod in ('fmanet', 'xgb', 'rules'):
                    y = g[(g.tier == t) & (g.model == mod)]
                    if len(y): r[f'{t}_{mod}'] = round(100 * float(y.identify.iloc[0]), 1)
            rows.append(r)
        out[key] = pd.DataFrame(rows).sort_values('x'); out[key].to_csv(os.path.join(OUT, f'severity_{key}.csv'), index=False)
    return out['cooling']


def transfer():
    s = pd.read_csv(os.path.join(TAB, 'main_sets.csv')); rows = []
    order = [('blind', 'Blind'), ('transfer_fsw', 'A'), ('transfer_deadtime', 'B'), ('transfer_ctrl', 'C'), ('transfer_device', 'D'), ('transfer_machine', 'E'), ('transfer_range', 'F')]
    for k, (st, lab) in enumerate(order):
        r = dict(k=k, set=lab)
        for t in 'MS':
            for mod in ('fmanet', 'xgb', 'rules'):
                x = s[(s.set == st) & (s.tier == t) & (s.model == mod)]
                r[f'{t}_{mod}'] = round(100 * float(x.acc_mean.iloc[0]), 2); r[f'{t}_{mod}_sd'] = round(100 * float(x.acc_std.iloc[0]), 2)
        rows.append(r)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, 'transfer.csv'), index=False)
    return df


def robust():
    r_ = pd.read_csv(os.path.join(TAB, 'robust.csv')); rows = []
    for k, tag in enumerate(['base', 'n2', 'n4', 'o2', 'o3', 'emi5', 'emi15']):
        r = dict(k=k, tag=tag)
        for tr, pre in (('robust', ''), ('robust_aug', 'aug_')):
            for mod in ('fmanet', 'xgb', 'rules'):
                x = r_[(r_.train == tr) & (r_.tier == 'S') & (r_.model == mod) & (r_.tag == tag)]
                if len(x): r[pre + mod] = round(100 * float(x.acc_mean.iloc[0]), 2); r[pre + mod + '_far'] = round(100 * float(x.far.iloc[0]), 1)
        rows.append(r)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, 'robust.csv'), index=False)
    rows = []
    for tag, e in (('tm_m10', -10), ('tm_m5', -5), ('tm_m2', -2), ('base', 0), ('tm_p2', 2), ('tm_p5', 5), ('tm_p10', 10)):
        r = dict(err=e)
        for mod in ('fmanet', 'xgb', 'rules'):
            x = r_[(r_.train == 'robust') & (r_.tier == 'S') & (r_.model == mod) & (r_.tag == tag)]
            r[mod] = round(100 * float(x.acc_mean.iloc[0]), 2); r[mod + '_far'] = round(100 * float(x.far.iloc[0]), 1); r[mod + '_recc'] = round(100 * float(x.rec_cooling_degradation.iloc[0]), 1)
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'thermal_error.csv'), index=False)
    return df


def alarms():
    p = pd.read_csv(os.path.join(TAB, 'main_prevalence.csv')); rows = []
    sel = [('M', 'fmanet', 0.0), ('M', 'fmanet', 0.9), ('M', 'xgb', 0.0), ('M', 'rules', 0.0), ('S', 'fmanet', 0.0), ('S', 'fmanet', 0.99), ('S', 'xgb', 0.0), ('S', 'rules', 0.0)]
    for k, (t, mod, tau) in enumerate(sel):
        x = p[(p.tier == t) & (p.model == mod) & ((p.tau - tau).abs() < 1e-6)].iloc[0]
        rows.append(dict(k=k, tier=t, model=mod, tau=tau, far=round(100 * x.far, 2), lo=round(100 * (x.far - x.far_lo), 2), hi=round(100 * (x.far_hi - x.far), 2),
                         ppv3=round(100 * x['ppv_0.001'], 1), ppv2=round(100 * x['ppv_0.01'], 1)))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, 'alarms.csv'), index=False)
    e = pd.read_csv(os.path.join(TAB, 'embedded_timing.csv')); e[['stage', 'ms_mean']].round(3).to_csv(os.path.join(OUT, 'timing.csv'), index=False)
    return df


def featgroups():
    f = pd.read_csv(os.path.join(TAB, 'featgroups.csv'))
    f = f.assign(acc=(100 * f.acc).round(1), recc=(100 * f.rec_cooling_degradation).round(1), recr=(100 * f.rec_rds_aging).round(1))[['tier', 'variant', 'acc', 'recc', 'recr']]
    f.to_csv(os.path.join(OUT, 'featgroups.csv'), index=False)
    return f


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    print(latency().to_string(index=False))
    for f in (models, confusion, severity, transfer, robust, alarms, featgroups):
        print(f.__name__); print(f().to_string(index=False))
