"""Writes paper/numbers.tex: every number quoted in the running text of the
manuscript is a macro generated here from results/tables, so that the text
cannot drift away from the results. Missing inputs give a visible marker."""
import json, os, re
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, 'results', 'tables')
M = {}


def put(name, value, fmt='{:.2f}'):
    assert re.fullmatch(r'[A-Za-z]+', name), name
    if isinstance(value, (float, np.floating)) and not np.isnan(value): value = round(float(value), 6); value += np.copysign(1e-7, value)   # ties round away from zero, as in the tables
    M[name] = '\\textbf{??}' if value is None or (isinstance(value, float) and np.isnan(value)) else (value if isinstance(value, str) else fmt.format(value))
    if re.fullmatch(r'[-+]0(\.0*)?', M[name]): M[name] = M[name][1:]                    # no signed zero
    elif re.match(r'-\d', M[name]): M[name] = '\\ensuremath{-}' + M[name][1:]             # minus sign instead of a hyphen, in text and math


def jload(name):
    p = os.path.join(TAB, name)
    return json.load(open(p)) if os.path.exists(p) else None


def cload(name, **kw):
    p = os.path.join(TAB, name)
    return pd.read_csv(p, **kw) if os.path.exists(p) else None


def g(d, *keys):
    for k in keys:
        if d is None or k not in d: return None
        d = d[k]
    return d


# ---------------------------------------------------------------- validation: datasheet
j = jload('validation_datasheet.json')
put('vdsEonErr', g(j, 'switching_err_pct_max', 'Eon'), '{:.1f}')
put('vdsErecErr', g(j, 'switching_err_pct_max', 'Erec'), '{:.1f}')
put('vdsEtotErr', g(j, 'switching_err_pct_max', 'Eon+Eoff+Erec'), '{:.1f}')
put('vdsZthErr', g(j, 'zth_curve_err_pct_max'), '{:.2f}')
put('vdsRthFitErr', g(j, 'rth_flow_fit_max_err_pct'), '{:.2f}')
# ---------------------------------------------------------------- validation: population
j = jload('validation_population.json')
put('vpN', g(j, 'n_total'), '{:d}'); put('vpNng', g(j, 'n_nongate'), '{:d}'); put('vpTrip', g(j, 'n_tripped'), '{:d}')
put('vpTjMed', g(j, 'tj_err_max_K', 'median')); put('vpTjPn', g(j, 'tj_err_max_K', 'p95')); put('vpTjMax', g(j, 'tj_err_max_K', 'max'))
put('vpLossMed', g(j, 'loss_err_pct_abs_above_200W', 'median')); put('vpLossPn', g(j, 'loss_err_pct_abs_above_200W', 'p95'))
put('vpLossMax', g(j, 'loss_err_pct_abs_above_200W', 'max'), '{:.1f}'); put('vpLossN', g(j, 'loss_err_pct_abs_above_200W', 'n'), '{:d}')
put('vpLossWMax', g(j, 'loss_err_W_abs', 'max'), '{:.1f}')
put('vpTqMed', g(j, 'torque_err_Nm_abs', 'median')); put('vpTqMax', g(j, 'torque_err_Nm_abs', 'max'))
thd = g(j, 'thd_i', 'median'); put('vpThdMed', None if thd is None else 100 * thd, '{:.1f}')
thd = g(j, 'thd_i', 'p95'); put('vpThdPn', None if thd is None else 100 * thd, '{:.1f}')
put('vpTjmaxMed', g(j, 'tj_max_C', 'median'), '{:.0f}'); put('vpTjmaxMax', g(j, 'tj_max_C', 'max'), '{:.0f}')
v_ = g(j, 'tj_err_rel', 'median'); put('vpTjRelMed', None if v_ is None else 100 * v_, '{:.1f}'); v_ = g(j, 'tj_err_rel', 'p95'); put('vpTjRelPn', None if v_ is None else 100 * v_, '{:.1f}')
put('vpRipMed', g(j, 'tj_ripple_K', 'median')); put('vpRipMax', g(j, 'tj_ripple_K', 'max'))
# ---------------------------------------------------------------- validation: device temperatures
d = cload('device_temps_summary.csv')
d = d.set_index('label') if d is not None else None
if True:
    for lab, tag in (('healthy', 'H'), ('rds_aging', 'R'), ('cooling_degradation', 'C')):
        for col, nm, f in (('rise_K_median', 'RiseMed', '{:.1f}'), ('rise_K_max', 'RiseMax', '{:.1f}'), ('ul_diff_K_max', 'UlMax', '{:.2f}'),
                           ('leg_spread_K_median', 'SpreadMed', '{:.1f}'), ('leg_spread_K_max', 'SpreadMax', '{:.1f}'),
                           ('j_to_ntc_K_median', 'JnMed', '{:.1f}'), ('j_to_ntc_K_max', 'JnMax', '{:.1f}')):
            put('dt' + tag + nm, float(d.loc[lab, col]) if d is not None and lab in d.index else None, f)
# ---------------------------------------------------------------- validation: thermal step cases (MATLAB)
t = cload('validation_thermal_steps.csv')
put('vtRmseMax', None if t is None else float(t.rmse_Tj.max())); put('vtMaxMax', None if t is None else float(t.max_Tj.max()))
ts = None if t is None else t[t.swing_Tj > 2]                     # cases with a load step
put('vtSwingMin', None if ts is None else float(ts.swing_Tj.min()), '{:.1f}'); put('vtSwingMax', None if ts is None else float(ts.swing_Tj.max()), '{:.1f}')
put('vtRelMax', None if ts is None else float((100 * ts.rmse_Tj / ts.swing_Tj).max()), '{:.1f}')
put('vtNodeRmseMax', None if t is None else float(t.rmse_Tn3.max()), '{:.3f}'); put('vtNodeMaxMax', None if t is None else float(t.max_Tn3.max()), '{:.2f}')
gt = cload('validation_gate_thermal.csv')
if gt is not None and len(gt):
    d = gt[[f'dTj_{i}' for i in range(1, 7)]].values; tm = gt[[f'TjMax_{i}' for i in range(1, 7)]].values - 273.15
    put('vgRiseA', float(d[0].max()), '{:.1f}'); put('vgDropA', float(-d[0].min()), '{:.1f}'); put('vgTjMaxA', float(tm[0].max()), '{:.0f}')
    put('vgRiseB', float(d[-1].max()), '{:.1f}'); put('vgDropB', float(-d[-1].min()), '{:.1f}'); put('vgTjMaxB', float(tm[-1].max()), '{:.0f}')
else:
    for n in ('vgRiseA', 'vgDropA', 'vgTjMaxA', 'vgRiseB', 'vgDropB', 'vgTjMaxB'): put(n, None)

# ---------------------------------------------------------------- main comparison (blind set, five seeds)
SHORT = dict(fmanet='Fm', xgb='Xgb', rules='Rule', concat_matched='Cat', rf='Rf', physics_only='Feat', electrical_only='Elec',
             thermal_only='Therm', reference='Ref', fmanet_no_physics='NoFeat', fmanet_random_proj='Rand', fmanet_zero_cond='ZeroCond',
             fmanet_no_inter='NoInter', fmanet_plus_et='PlusEt', early='Early', late_fusion='Late', lmf='Lmf')
FUSION = ['fmanet', 'concat_matched', 'concat_plain', 'early', 'late_fusion', 'gmu', 'film', 'mmtm', 'lmf', 'xattn', 'reference']
m = cload('main_blind.csv')
for t in 'MES':
    for mod, sh in SHORT.items():
        r = None if m is None else m[(m.tier == t) & (m.model == mod)]
        r = None if r is None or len(r) == 0 else r.iloc[0]
        for col, nm in (('acc_mean', 'Acc'), ('acc_std', 'AccSd'), ('f1_mean', 'Fone'), ('acc3_mean', 'AccThree'), ('rec_healthy', 'RecH'), ('rec_rds_aging', 'RecR'),
                        ('rec_cooling_degradation', 'RecC'), ('rec_gate_open', 'RecG'), ('prec_healthy', 'PrecH'), ('prec_rds_aging', 'PrecR'), ('prec_cooling_degradation', 'PrecC')):
            put('m' + sh + t + nm, None if r is None else 100 * float(r[col]), '{:.1f}')
        if mod != 'fmanet':
            put('m' + sh + t + 'Diff', None if r is None else -100 * float(r['ref_minus']), '{:+.1f}')
            put('m' + sh + t + 'DiffLo', None if r is None else -100 * float(r['ref_minus_hi']), '{:+.1f}')
            put('m' + sh + t + 'DiffHi', None if r is None else -100 * float(r['ref_minus_lo']), '{:+.1f}')
            put('m' + sh + t + 'P', None if r is None else float(r['p_boot']), '{:.2f}')
    f = None if m is None else m[(m.tier == t) & m.model.isin(FUSION)]
    put('mFus' + t + 'Min', None if f is None or len(f) == 0 else 100 * float(f.acc_mean.min()), '{:.1f}')
    put('mFus' + t + 'Max', None if f is None or len(f) == 0 else 100 * float(f.acc_mean.max()), '{:.1f}')
    put('mFus' + t + 'RecCMin', None if f is None or len(f) == 0 else 100 * float(f.rec_cooling_degradation.min()), '{:.0f}')
    put('mFus' + t + 'RecCMax', None if f is None or len(f) == 0 else 100 * float(f.rec_cooling_degradation.max()), '{:.0f}')
    put('mFus' + t + 'ThreeMin', None if f is None or len(f) == 0 else 100 * float(f.acc3_mean.min()), '{:.1f}')
    put('mFus' + t + 'ThreeMax', None if f is None or len(f) == 0 else 100 * float(f.acc3_mean.max()), '{:.1f}')
    ab = None if m is None else m[(m.tier == t) & m.model.isin(['fmanet_random_proj', 'fmanet_no_inter', 'fmanet_ep_only', 'fmanet_tp_only', 'fmanet_plus_et', 'fmanet_only_et', 'fmanet_zero_cond', 'fmanet_no_mask'])]
    put('mAbl' + t + 'MaxAbs', None if ab is None or len(ab) == 0 else 100 * float(ab.ref_minus.abs().max()), '{:.1f}')
cr = None if m is None else m[m.model.isin(['fmanet', 'xgb'])].rec_cooling_degradation
put('mCoolRecMin', None if cr is None or len(cr) == 0 else 100 * float(cr.min()), '{:.0f}'); put('mCoolRecMax', None if cr is None or len(cr) == 0 else 100 * float(cr.max()), '{:.0f}')
# statements of the running text that are not expressed by a macro: warn when the results no longer support them
CHECKS = []
if m is not None:
    sig = sorted((r.model, r.tier) for r in m[m.model.isin(FUSION) & (m.model != 'fmanet') & (m.p_boot < 0.05)].itertuples())
    CHECKS.append(('fusion networks that differ significantly from FMANet are reference/S and lmf/S', sig == [('lmf', 'S'), ('reference', 'S')], sig))
    ab_ = m[m.model.isin(['fmanet_random_proj', 'fmanet_no_inter', 'fmanet_ep_only', 'fmanet_tp_only', 'fmanet_plus_et', 'fmanet_only_et', 'fmanet_zero_cond', 'fmanet_no_mask'])]
    bad = sorted((r.model, r.tier) for r in ab_.itertuples() if r.ref_minus_lo > 0 or r.ref_minus_hi < 0)
    CHECKS.append(('no component control has an interval that excludes zero', not bad, bad))
    best = m[m.model.isin(['xgb', 'rf'])].groupby('tier').acc_mean.max(); fmx = m[m.model.isin(FUSION)].groupby('tier').acc_mean.max()
    CHECKS.append(('feature classifiers are at least as good as the fusion networks in every tier', bool((best >= fmx - 1e-9).all()), (best - fmx).round(3).to_dict()))
    xg_ = m[m.model == 'xgb'].set_index('tier').acc_mean.reindex(fmx.index)
    CHECKS.append(('boosted trees are at least as accurate as every fusion network in every tier', bool((xg_ >= fmx - 1e-9).all()), (xg_ - fmx).round(3).to_dict()))
# ---------------------------------------------------------------- calibration
cr = cload('main_calibration_runs.csv')
for t in 'MS':
    for mod, sh in (('fmanet', 'Fm'), ('xgb', 'Xgb')):
        for cal, cn in (('raw', 'Raw'), ('temp', 'Ts')):
            r = None if cr is None else cr[(cr.tier == t) & (cr.model == mod) & (cr.cal == cal)]
            ok = r is not None and len(r) > 0
            put('c' + sh + t + cn + 'Ece', 100 * float(r.ece_mass.mean()) if ok else None, '{:.1f}')
            put('c' + sh + t + cn + 'EceSd', 100 * float(r.ece_mass.std()) if ok else None, '{:.1f}')
            put('c' + sh + t + cn + 'Nll', float(r.nll.mean()) if ok else None, '{:.3f}')
            put('c' + sh + t + cn + 'T', float(r['T'].mean()) if ok else None, '{:.2f}')
# ---------------------------------------------------------------- missing-modality stress
st = cload('stress_missing.csv')
for t in 'MS':
    for mod, sh in (('fmanet', 'Fm'), ('fmanet_no_mask', 'NoMask'), ('reference', 'Ref')):
        for case, cn in (('none', 'All'), ('no_feat', 'NoFeat'), ('no_slow', 'NoSlow'), ('no_fast', 'NoFast')):
            r = None if st is None else st[(st.tier == t) & (st.model == mod) & (st.case == case)]
            put('s' + sh + t + cn, None if r is None or len(r) == 0 else 100 * float(r.acc.iloc[0]), '{:.1f}')
# ---------------------------------------------------------------- window length
w = cload('window.csv')
for tag, tn in (('base', 'Base'), ('w06', 'Six'), ('w09', 'Nine'), ('w12', 'Twelve'), ('s2', 'SlowTwo'), ('s5', 'SlowFive')):
    for t in 'MS':
        for mod, sh in (('fmanet', 'Fm'), ('xgb', 'Xgb'), ('rules', 'Rule')):
            r = None if w is None else w[(w.tag == tag) & (w.tier == t) & (w.model == mod)]
            ok = r is not None and len(r) > 0
            put('w' + sh + t + tn + 'Acc', 100 * float(r.acc_mean.iloc[0]) if ok else None, '{:.1f}')
            put('w' + sh + t + tn + 'RecC', 100 * float(r.rec_cooling_degradation.iloc[0]) if ok else None, '{:.0f}')
            put('w' + sh + t + tn + 'RecG', 100 * float(r.rec_gate_open.iloc[0]) if ok else None, '{:.1f}')
# ---------------------------------------------------------------- cooling class by severity and load
cb = cload('main_cooling_breakdown.csv')
for by, bn in (('flow', 'Flow'), ('power', 'Pow'), ('healthy_power', 'HPow')):
    for q, qn in ((1, 'One'), (2, 'Two'), (3, 'Three'), (4, 'Four')):
        r = None if cb is None else cb[(cb.tier == 'M') & (cb.model == 'fmanet') & (cb.by == by) & (cb.quartile == q)]
        ok = r is not None and len(r) > 0
        put('k' + bn + qn, 100 * float(r.rate.iloc[0]) if ok else None, '{:.0f}')
        put('k' + bn + qn + 'Lo', float(r.lo.iloc[0]) if ok else None, '{:.1f}'); put('k' + bn + qn + 'Hi', float(r.hi.iloc[0]) if ok else None, '{:.1f}')
# ---------------------------------------------------------------- sampling scheme, anti-aliasing filter, offsets
sp = cload('sampling.csv')
for tag, tn in (('base', 'Base'), ('adc50', 'AdcFifty'), ('adc100', 'AdcHundred'), ('aaf20', 'AafTwenty'), ('aaf0', 'AafNone'), ('aaf2o40', 'AafSecond'), ('off03', 'Off')):
    for t in 'MS':
        for mod, sh in (('fmanet', 'Fm'), ('xgb', 'Xgb'), ('rules', 'Rule')):
            r = None if sp is None else sp[(sp.tag == tag) & (sp.tier == t) & (sp.model == mod)]
            ok = r is not None and len(r) > 0
            put('p' + sh + t + tn + 'Acc', 100 * float(r.acc_mean.iloc[0]) if ok else None, '{:.1f}')
            put('p' + sh + t + tn + 'RecC', 100 * float(r.rec_cooling_degradation.iloc[0]) if ok else None, '{:.0f}')
            put('p' + sh + t + tn + 'RecH', 100 * float(r.rec_healthy.iloc[0]) if ok else None, '{:.0f}')
            put('p' + sh + t + tn + 'RecR', 100 * float(r.rec_rds_aging.iloc[0]) if ok else None, '{:.0f}')
for t in 'MS':
    r = None if sp is None else sp[(sp.tier == t) & (sp.model == 'fmanet') & sp.tag.isin(['base', 'adc50', 'adc100', 'aaf20', 'aaf0', 'aaf2o40'])]
    put('pFm' + t + 'SampMin', None if r is None or len(r) == 0 else 100 * float(r.acc_mean.min()), '{:.1f}')
    put('pFm' + t + 'SampMax', None if r is None or len(r) == 0 else 100 * float(r.acc_mean.max()), '{:.1f}')
for mod, sh in (('fmanet', 'Fm'), ('xgb', 'Xgb')):          # accuracy of the healthy/aging split (two classes, 200 blind scenarios) over the six configurations
    r = None if sp is None else sp[(sp.tier == 'M') & (sp.model == mod) & sp.tag.isin(['base', 'adc50', 'adc100', 'aaf20', 'aaf0', 'aaf2o40'])]
    two = None if r is None or len(r) == 0 else 50 * (r.rec_healthy + r.rec_rds_aging)
    put('p' + sh + 'MTwoMin', None if two is None else float(two.min()), '{:.0f}'); put('p' + sh + 'MTwoMax', None if two is None else float(two.max()), '{:.0f}')
# ---------------------------------------------------------------- training-set size
ds = cload('datasize.csv')
for fr, fn in ((0.125, 'Eighth'), (0.25, 'Quarter'), (0.5, 'Half'), (1.0, 'Full')):
    for t in 'MS':
        for mod, sh in (('fmanet', 'Fm'), ('xgb', 'Xgb'), ('concat_matched', 'Cat')):
            r = None if ds is None else ds[(ds.frac == fr) & (ds.tier == t) & (ds.model == mod)]
            put('z' + sh + t + fn, None if r is None or len(r) == 0 else 100 * float(r.acc_mean.iloc[0]), '{:.1f}')
# ---------------------------------------------------------------- negative-sequence indicator (tier M aging)
j = jload('negseq_check.json')
put('nsAucBlind', g(j, 'blind', 'auc_1or2_legs')); put('nsAucDev', g(j, 'dev', 'auc_1or2_legs'))
# ---------------------------------------------------------------- latency
lt = cload('latency_lat_train2_latency.csv'); vf = cload('latency_vds_flag.csv')
for dly, nm in ((0.25, 'Q'), (1.0, 'One'), (2.0, 'Two'), (5.0, 'Five')):
    for t in 'MS':
        for mod, sh in (('fmanet', 'Fm'), ('xgb', 'Xgb'), ('rules', 'Rule'), ('concat_matched', 'Cat')):
            r = None if lt is None else lt[(lt.tier == t) & (lt.model == mod) & (lt.delay_ms == dly)]
            v_ = None if r is None or len(r) == 0 else 100 * float(r.detect.iloc[0]); put('l' + sh + t + nm, v_, '{:.1f}' if v_ is not None and 99.5 <= v_ < 100 else '{:.0f}')
    r = None if lt is None else lt[lt.delay_ms == dly]
    put('lBound' + nm, None if r is None or len(r) == 0 else 100 * float(r.bound_current.mean()), '{:.0f}')
    r = None if vf is None else vf[vf.delay_ms == dly]
    put('lFlag' + nm, None if r is None or len(r) == 0 else 100 * float(r.det_any.iloc[0]), '{:.0f}')
    put('lFlagInt' + nm, None if r is None or len(r) == 0 else 100 * float(r.det_any_int.iloc[0]), '{:.0f}')
for t in 'MS':
    for mod, sh in (('fmanet', 'Fm'), ('xgb', 'Xgb'), ('rules', 'Rule')):
        r = None if lt is None else lt[(lt.tier == t) & (lt.model == mod)]
        put('l' + sh + t + 'False', None if r is None or len(r) == 0 else 100 * float(r.false_gate.mean()), '{:.1f}')

# ---------------------------------------------------------------- severity sweep and compound faults
NUM = {1: 'One', 2: 'Two', 3: 'Three', 4: 'Four', 5: 'Five', 6: 'Six', 7: 'Seven', 8: 'Eight'}
RTH = lambda q: 0.0700 + 0.0692 * q ** -0.359                  # eq. (rthq) of the manuscript
sv = cload('main_severity.csv')
for lab, ln, rev in (('rds_aging', 'R', False), ('cooling_degradation', 'C', True), ('gate_open', 'G', False)):
    lev = [] if sv is None else sorted(sv[sv.label == lab].severity.unique(), reverse=rev)       # mildest level first
    for i in range(1, 9):
        for t in 'MS':
            for mod, sh in (('fmanet', 'Fm'), ('xgb', 'Xgb'), ('rules', 'Rule')):
                r = None if sv is None or i > len(lev) else sv[(sv.label == lab) & (sv.tier == t) & (sv.model == mod) & (sv.severity == lev[i - 1])]
                ok = r is not None and len(r) > 0
                put('y' + sh + t + ln + NUM[i], 100 * float(r.identify.iloc[0]) if ok else None, '{:.0f}')
                if ln == 'G' and i > 2: M.pop('y' + sh + t + ln + NUM[i], None)                 # gate-open: only the two shortest duty cycles are quoted
        if ln == 'C': put('yRth' + NUM[i], None if i > len(lev) else 100 * (RTH(lev[i - 1]) / RTH(10.0) - 1), '{:.0f}')
if sv is not None:                                             # tier S, on-resistance increase of 10 % and more: lowest identification rate of the three methods
    x_ = sv[(sv.label == 'rds_aging') & (sv.tier == 'S') & sv.model.isin(['fmanet', 'xgb', 'rules']) & (sv.severity >= 0.0999)]
    put('ySRMinTen', 100 * float(x_.identify.min()), '{:.0f}')
    x_ = sv[(sv.label == 'rds_aging') & (sv.tier == 'M') & sv.model.isin(['fmanet', 'xgb'])]
    put('yMRMin', 100 * float(x_.identify.min()), '{:.0f}'); put('yMRMax', 100 * float(x_.identify.max()), '{:.0f}')
    cl = lambda mod, t: sv[(sv.label == 'cooling_degradation') & (sv.tier == t) & (sv.model == mod)].sort_values('severity', ascending=False).identify.values   # mildest first
    put('yFmMCSevMin', 100 * float(cl('fmanet', 'M')[4:].min()), '{:.0f}'); put('yFmMCSevMax', 100 * float(cl('fmanet', 'M')[4:].max()), '{:.0f}')
    CHECKS.append(('learned classifiers identify > 50 % of the cooling faults at level three and > 80 % at level four (tier M)',
                   bool(min(cl('fmanet', 'M')[2], cl('xgb', 'M')[2]) > 0.5 and min(cl('fmanet', 'M')[3], cl('xgb', 'M')[3]) > 0.8 and max(cl('fmanet', 'M')[1], cl('xgb', 'M')[1]) < 0.5), None))
    CHECKS.append(('rule chain identifies > 50 % of the cooling faults from level six only (tier M)', bool(cl('rules', 'M')[5] > 0.5 and cl('rules', 'M')[4] < 0.5), None))
    x_ = sv[(sv.label == 'gate_open') & sv.model.isin(['xgb', 'rules'])]
    CHECKS.append(('boosted trees and rule chain identify every gate-open fault of the severity set', bool((x_.identify > 0.9999).all()), float(x_.identify.min())))
    x_ = sv[(sv.label == 'gate_open') & (sv.severity >= 0.35)]
    CHECKS.append(('all methods identify every gate-open fault with a blocked fraction of 0.35 or more', bool((x_.identify > 0.9999).all()), float(x_.identify.min())))
for t in 'MS':
    cm = cload(f'main_cm_fmanet_{t}_blind.csv', index_col=0)
    put('yFm' + t + 'HealthyAsCool', None if cm is None else 100 * cm.loc['healthy', 'cooling_degradation'] / cm.loc['healthy'].sum(), '{:.0f}')
cp = cload('main_compound.csv')
for t in 'MS':
    for mod, sh in (('fmanet', 'Fm'), ('xgb', 'Xgb'), ('rules', 'Rule')):
        for lab, ln in (('aging+cooling', 'AC'), ('gate+cooling', 'GC')):
            r = None if cp is None else cp[(cp.tier == t) & (cp.model == mod) & (cp.label == lab)]
            ok = r is not None and len(r) > 0
            for col, cn in (('pred_healthy', 'H'), ('pred_gate_open', 'G'), ('pred_rds_aging', 'R'), ('pred_cooling_degradation', 'C')):
                put('x' + ln + sh + t + cn, 100 * float(r[col].iloc[0]) if ok else None, '{:.0f}')
# ---------------------------------------------------------------- shifted sets, healthy recalibration, few-shot adaptation
SETS = dict(transfer_fsw='A', transfer_deadtime='B', transfer_ctrl='C', transfer_device='D', transfer_machine='E', transfer_range='F', blind='Blind')
ms = cload('main_sets.csv')
for t in 'MS':
    for mod, sh in (('fmanet', 'Fm'), ('xgb', 'Xgb'), ('rules', 'Rule'), ('concat_matched', 'Cat'), ('physics_only', 'Feat')):
        for st, sn in SETS.items():
            r = None if ms is None else ms[(ms.tier == t) & (ms.model == mod) & (ms.set == st)]
            ok = r is not None and len(r) > 0
            put('t' + sh + t + sn, 100 * float(r.acc_mean.iloc[0]) if ok else None, '{:.1f}')
            if sn in ('D', 'F', 'Blind'): put('t' + sh + t + sn + 'RecH', 100 * float(r.rec_healthy.iloc[0]) if ok else None, '{:.0f}')
        r = None if ms is None else ms[(ms.tier == t) & (ms.model == mod) & ms.set.str.startswith('transfer')]
        put('t' + sh + t + 'Min', None if r is None or len(r) == 0 else 100 * float(r.acc_mean.min()), '{:.1f}')
        put('t' + sh + t + 'Max', None if r is None or len(r) == 0 else 100 * float(r.acc_mean.max()), '{:.1f}')
if ms is not None:
    b_ = ms[ms.set == 'blind'].set_index(['tier', 'model']).acc_mean
    x_ = ms[(ms.tier == 'S') & ms.model.isin(['fmanet', 'xgb']) & ms.set.isin(['transfer_fsw', 'transfer_deadtime', 'transfer_ctrl', 'transfer_machine'])]
    put('tLearnSMaxDrop', 100 * max(float(b_[('S', r.model)] - r.acc_mean) for r in x_.itertuples()), '{:.1f}')
    x_ = ms[(ms.tier == 'S') & (ms.model == 'rules') & ms.set.str.startswith('transfer')]
    put('tRuleSLower', int((x_.acc_mean < b_[('S', 'rules')] - 1e-9).sum()), '{:d}')
fr = cload('fewshot.runs.csv')
fw = None if fr is None else fr.pivot_table(index=['set', 'tier', 'model', 'k', 'seed'], columns='proto', values='acc').reset_index()
for t in 'MS':
    for mod, sh in (('fmanet', 'Fm'), ('xgb', 'Xgb'), ('concat_matched', 'Cat'), ('physics_only', 'Feat')):
        for k, kn in ((2, 'Two'), (5, 'Five'), (10, 'Ten')):
            r = None if fw is None else fw[(fw.tier == t) & (fw.model == mod) & (fw.k == k)]
            ok = r is not None and len(r) > 0
            put('f' + sh + t + kn + 'Recal', 100 * float((r.recal - r.zero).mean()) if ok else None, '{:+.1f}')      # mean over the six sets and five seeds
            put('f' + sh + t + kn + 'Tune', 100 * float((r.tune - r.zero).mean()) if ok else None, '{:+.1f}')
            d = None if not ok else r[r.set == 'transfer_device']
            for proto, pn in (('zero', 'Zero'), ('recal', 'Recal'), ('tune', 'Tune')):
                put('f' + sh + t + 'D' + kn + pn, 100 * float(d[proto].mean()) if ok and len(d) else None, '{:.1f}')
if fw is not None:
    g_ = fw.assign(dr=fw.recal - fw.zero, dt=fw.tune - fw.zero).groupby(['tier', 'model', 'k'])[['dr', 'dt']].mean()
    put('fRecalTwoLossMax', -100 * float(g_.xs(2, level='k').dr.min()), '{:.1f}'); put('fRecalTwoLossMin', -100 * float(g_.xs(2, level='k').dr.max()), '{:.1f}')
    put('fRecalTenMin', 100 * float(g_.xs(10, level='k').dr.min()), '{:+.1f}'); put('fRecalTenMax', 100 * float(g_.xs(10, level='k').dr.max()), '{:+.1f}')
    put('fTuneTenMin', 100 * float(g_.xs(10, level='k').dt.min()), '{:+.1f}'); put('fTuneTenMax', 100 * float(g_.xs(10, level='k').dt.max()), '{:+.1f}')
    CHECKS.append(('healthy recalibration with two records lowers the mean accuracy of every model', bool((g_.xs(2, level='k').dr < 0).all()), g_.xs(2, level='k').dr.round(3).to_dict()))
    put('fNTestMin', int(fr[fr.k == 10].n_test.min()), '{:d}'); put('fNTestMax', int(fr[fr.k == 10].n_test.max()), '{:d}')
# ---------------------------------------------------------------- degraded sensors and thermal-model error
rb = cload('robust.csv')
TAGS = dict(base='Base', n2='NTwo', n4='NFour', o2='OTwo', o3='OThree', emi5='EmiFive', emi15='EmiFifteen', tm_m10='TmMinusTen', tm_m5='TmMinusFive',
            tm_m2='TmMinusTwo', tm_p2='TmPlusTwo', tm_p5='TmPlusFive', tm_p10='TmPlusTen')
for tr, tn in (('robust', 'r'), ('robust_aug', 'ra')):
    for t in 'MS':
        for mod, sh in (('fmanet', 'Fm'), ('xgb', 'Xgb'), ('rules', 'Rule'), ('physics_only', 'Feat')):
            for tag, gn in TAGS.items():
                if tr == 'robust_aug' and tag.startswith('tm_'): continue
                r = None if rb is None else rb[(rb.train == tr) & (rb.tier == t) & (rb.model == mod) & (rb.tag == tag)]
                ok = r is not None and len(r) > 0
                put(tn + sh + t + gn + 'Acc', 100 * float(r.acc_mean.iloc[0]) if ok else None, '{:.1f}')
                put(tn + sh + t + gn + 'Far', 100 * float(r.far.iloc[0]) if ok else None, '{:.0f}')
                put(tn + sh + t + gn + 'FarG', 100 * float(r.far_gate.iloc[0]) if ok else None, '{:.0f}')
                put(tn + sh + t + gn + 'RecC', 100 * float(r.rec_cooling_degradation.iloc[0]) if ok else None, '{:.0f}')
if rb is not None:
    th = rb[(rb.train == 'robust') & rb.tag.str.startswith('tm_') & rb.model.isin(['fmanet', 'xgb'])].merge(
        rb[(rb.train == 'robust') & (rb.tag == 'base')][['tier', 'model', 'acc_mean']], on=['tier', 'model'], suffixes=('', '_base'))
    th['d'] = 100 * (th.acc_mean - th.acc_mean_base); th['lvl'] = th.tag.str.extract(r'(\d+)$')[0].astype(int)
    for lv, ln in ((2, 'Two'), (5, 'Five'), (10, 'Ten')):
        put('rThermMaxAbs' + ln, float(th[th.lvl == lv].d.abs().max()), '{:.1f}')
    em = rb[(rb.train == 'robust') & rb.tag.isin(['emi5', 'emi15']) & rb.model.isin(['fmanet', 'xgb'])].merge(
        rb[(rb.train == 'robust') & (rb.tag == 'base')][['tier', 'model', 'acc_mean']], on=['tier', 'model'], suffixes=('', '_base'))
    put('rEmiMaxDrop', 100 * float((em.acc_mean_base - em.acc_mean).max()), '{:.1f}')
    nz = rb[(rb.train == 'robust') & rb.tag.isin(['n2', 'n4']) & rb.model.isin(['fmanet', 'xgb'])].merge(
        rb[(rb.train == 'robust') & (rb.tag == 'base')][['tier', 'model', 'acc_mean']], on=['tier', 'model'], suffixes=('', '_base'))
    put('rNoiseMaxDrop', 100 * float((nz.acc_mean_base - nz.acc_mean).max()), '{:.1f}')
    ag = rb[(rb.train == 'robust_aug') & (rb.tag == 'base') & rb.model.isin(['fmanet', 'xgb'])].merge(
        rb[(rb.train == 'robust') & (rb.tag == 'base')][['tier', 'model', 'acc_mean']], on=['tier', 'model'], suffixes=('', '_base'))
    put('raNomMaxCost', 100 * float((ag.acc_mean_base - ag.acc_mean).max()), '{:.1f}')
# ---------------------------------------------------------------- false alarms and prevalence
pv = cload('main_prevalence.csv')
put('qNHealthy', None if pv is None else int(pv.n_healthy.iloc[0]), '{:d}')
put('qFarFloor', None if pv is None else 100 * 1.96 ** 2 / (int(pv.n_healthy.iloc[0]) + 1.96 ** 2), '{:.1f}')   # Wilson upper bound for zero alarms
cm_ = cload('main_cm_fmanet_M_blind.csv', index_col=0)
put('qFmMFalseAgingShare', None if cm_ is None else 100 * cm_.loc['healthy', 'rds_aging'] / (cm_.loc['healthy'].sum() - cm_.loc['healthy', 'healthy']), '{:.0f}')
pc = lambda v: None if v is None else 100 * float(v)
fpc = lambda v: '{:.1f}' if v is not None and v < 9.95 else '{:.0f}'
for t in 'MS':
    for mod, sh in (('fmanet', 'Fm'), ('xgb', 'Xgb'), ('rules', 'Rule')):
        for tau, un in ((0.0, 'Zero'), (0.9, 'Ninety'), (0.99, 'NinetyNine')):
            if mod == 'rules' and tau > 0: continue                                              # the rule chain has no graded confidence
            r = None if pv is None else pv[(pv.tier == t) & (pv.model == mod) & (np.isclose(pv.tau, tau))]
            r = None if r is None or len(r) == 0 else r.iloc[0]; nm = 'q' + sh + t + un
            for col, cn in (('far', 'Far'), ('far_hi', 'FarHi'), ('ppv_0.01', 'PpvTwo'), ('ppv_0.001', 'PpvThree'), ('ppv_lo_0.01', 'PpvTwoLo'), ('ppv_lo_0.001', 'PpvThreeLo')):
                v = None if r is None else pc(r[col]); put(nm + cn, v, fpc(v))
            for col, cn in (('tpr', 'Tpr'), ('tpr_gate_open', 'TprG'), ('tpr_rds_aging', 'TprR'), ('tpr_cooling_degradation', 'TprC')):
                v = None if r is None else pc(r[col]); put(nm + cn, v, '{:.1f}' if v is not None and 99.5 <= v < 100 else '{:.0f}')

# ---------------------------------------------------------------- cost: microcontroller measurement and desktop reference
# The embedded figures are only released when the firmware was built from the models of the current results
# (export_info.json: src == 'v3'); measurements made with archived models stay pending.
ip = os.path.join(ROOT, 'embedded', 'diag_bench', 'export_info.json'); info = json.load(open(ip)) if os.path.exists(ip) else None
live = info is not None and info.get('src') == 'v3'
et = cload('embedded_timing.csv') if live else None; ec = cload('embedded_check.csv') if live else None; eq = cload('embedded_quant.csv') if live else None
cc = cload('cost_chain.csv')
def stage(df, name, col):
    if df is None: return None
    r = df[df.stage == name]
    return None if len(r) == 0 or pd.isna(r[col].iloc[0]) else float(r[col].iloc[0])
def tsum(*names):
    v = [stage(et, n, 'ms_mean') for n in names]
    return None if any(x is None for x in v) else float(sum(v))
put('eCpuMhz', None if et is None else int(et.cpu_mhz.iloc[0]), '{:d}')
put('eFlagMs', stage(et, 'vds_flag', 'ms_mean'), '{:.1f}'); put('eFeatMs', stage(et, 'features', 'ms_mean'), '{:.0f}')
put('eFeatMsMin', stage(et, 'features', 'ms_min'), '{:.0f}'); put('eFeatMsMax', stage(et, 'features', 'ms_max'), '{:.0f}')
put('eScaleMs', stage(et, 'scale', 'ms_mean'), '{:.1f}'); put('eRuleMs', stage(et, 'rules', 'ms_mean'), '{:.2f}'); put('eTreeMs', stage(et, 'trees', 'ms_mean'), '{:.0f}')
v = stage(et, 'fmanet_fixed', 'ms_mean'); put('eNetFixS', None if v is None else v / 1e3, '{:.1f}')
v = stage(et, 'fmanet_float', 'ms_mean'); put('eNetFloatS', None if v is None else v / 1e3, '{:.0f}')
v = tsum('features', 'scale', 'rules'); put('eChainRuleS', None if v is None else v / 1e3, '{:.2f}')
v = tsum('features', 'scale', 'trees'); put('eChainTreeS', None if v is None else v / 1e3, '{:.2f}')
v = tsum('features', 'scale', 'fmanet_fixed'); put('eChainNetS', None if v is None else v / 1e3, '{:.1f}')
a_, b_ = stage(et, 'fmanet_fixed', 'ms_mean'), stage(et, 'trees', 'ms_mean'); put('eNetOverTree', None if a_ is None or not b_ else a_ / b_, '{:.0f}')
conv_mac = None if info is None else sum(v for k, v in info['mac'].items() if k != 'dense')
put('eNsPerMacFix', None if a_ is None or not conv_mac else 1e6 * a_ / conv_mac, '{:.0f}')
a_ = stage(et, 'fmanet_float', 'ms_mean'); put('eUsPerMacFloat', None if a_ is None or info is None else 1e3 * a_ / info['mac_total'], '{:.1f}')
put('eParamsK', None if info is None else info['params'] / 1e3, '{:.0f}'); put('eMacM', None if info is None else info['mac_total'] / 1e6, '{:.1f}')
put('eTrees', None if info is None else info['trees'], '{:d}'); put('eTreeNodesK', None if info is None else info['tree_nodes'] / 1e3, '{:.1f}')
def sci_up(v):
    """Upper bound of v with one significant digit, for use in math mode (e.g. 5\\times10^{-4})."""
    if v is None or v <= 0: return None
    e = int(np.floor(np.log10(v))); m = int(np.ceil(v / 10.0 ** e - 1e-9))
    if m == 10: m, e = 1, e + 1
    return (f'{m}\\times' if m > 1 else '') + f'10^{{{e}}}'
put('eFeatErr', None if ec is None else sci_up(float(ec.feat_scaled.max()))); put('eTests', None if ec is None else len(ec), '{:d}')
ok = None if ec is None else int(((ec.cls_rule == ec.ref_rule) & (ec.err_trees < 0.01) & (ec.err_fixed < 0.01) & (ec.err_float < 0.01)).sum()); put('eTestsAgree', ok, '{:d}')
v = stage(et, 'vds_flag', 'ms_mean'); put('eFlagUsPerSample', None if v is None or info is None else 1e3 * v / 540.0, '{:.0f}')
put('eLogitErrFloat', None if ec is None else sci_up(float(ec.err_float.max()))); put('eLogitErrFix', None if ec is None else sci_up(float(ec.err_fixed.max())))
put('eTreeErr', None if ec is None else float(ec.err_trees.max()), '{:.3f}')
put('eQuantAgree', None if eq is None else 100 * float(eq.agree_fixed.min()), '{:.1f}'); put('eQuantDlogit', None if eq is None else float(eq.max_dlogit_fixed.max()), '{:.2f}')
put('eQuantAccDiff', None if eq is None else 100 * float((eq.acc_fixed - eq.acc_torch).abs().max()), '{:.1f}'); put('eQuantSeeds', None if eq is None else len(eq), '{:d}')
for st, nm in (('features', 'Feat'), ('scale', 'Scale'), ('rules', 'Rule'), ('trees', 'Tree'), ('fmanet', 'Net')):
    put('eDesk' + nm + 'Ms', stage(cc, st, 'ms_median'), '{:.2f}')

# ---------------------------------------------------------------- feature-group control (boosted trees, blind set)
fg = cload('featgroups.csv')
FGV = (('full', 'Full'), ('no_observer', 'NoObs'), ('no_model', 'NoModel'), ('no_current', 'NoCur'), ('no_ron', 'NoRon'), ('no_ron_rel', 'NoRonRel'), ('no_vdsflag', 'NoFlag'))
def fgv(t, var, col):
    r = None if fg is None else fg[(fg.tier == t) & (fg.variant == var)]
    return None if r is None or len(r) == 0 else 100 * float(r[col].iloc[0])
for t in 'MS':
    for var, sh in FGV:
        if fgv(t, var, 'acc') is None and var != 'full': continue
        put('g' + t + sh + 'Acc', fgv(t, var, 'acc'), '{:.1f}')
        put('g' + t + sh + 'RecC', fgv(t, var, 'rec_cooling_degradation'), '{:.0f}')
        put('g' + t + sh + 'RecR', fgv(t, var, 'rec_rds_aging'), '{:.0f}')
if fg is not None:
    dc = [fgv(t, 'full', 'rec_cooling_degradation') - fgv(t, 'no_model', 'rec_cooling_degradation') for t in 'MS']
    da = [fgv(t, 'full', 'acc') - fgv(t, 'no_model', 'acc') for t in 'MS']
    put('gModelRecCGainMin', min(dc), '{:.0f}'); put('gModelRecCGainMax', max(dc), '{:.0f}')
    put('gModelAccGainMin', min(da), '{:.1f}'); put('gModelAccGainMax', max(da), '{:.1f}')
    CHECKS.append(('feature-group control: gate-open recall is 100 % in every variant', bool((fg.rec_gate_open > 0.9999).all()), float(fg.rec_gate_open.min())))
    CHECKS.append(('feature-group control: without the on-resistance ratios tier S falls back to the tier-M accuracy (within 1 point) and aging to chance',
                   bool(abs(fgv('S', 'no_ron', 'acc') - fgv('M', 'full', 'acc')) < 1.0 and fgv('S', 'no_ron', 'rec_rds_aging') < 60), fgv('S', 'no_ron', 'acc')))
    CHECKS.append(('feature-group control: removing the current-symmetry group or the on-state flags changes the accuracy by less than 1.5 points',
                   bool(max(abs(fgv(t, v_, 'acc') - fgv(t, 'full', 'acc')) for t, v_ in (('M', 'no_current'), ('S', 'no_current'), ('S', 'no_vdsflag'))) < 1.5), None))
with open(os.path.join(ROOT, 'paper', 'numbers.tex'), 'w', encoding='utf-8') as f:
    f.write('% generated by py/paper_numbers.py -- do not edit\n')
    for k in sorted(M):
        f.write(f'\\newcommand{{\\{k}}}{{{M[k]}}}\n')
print(len(M), 'macros;', sum('??' in v for v in M.values()), 'pending')
for name, ok, detail in CHECKS:
    print('text check', 'ok    ' if ok else 'FAILED', name, '' if ok else detail)
