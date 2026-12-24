"""Sensor layer and feature extraction of the v3 benchmark.

Reads the noise-free simulation records (data/raw/<set>/sNNNNN.mat) and writes
one data set per sensor configuration (data/ds/<tag>/<set>.npz):
  fast  (n, 8, 540)  phase currents, commanded phase voltages, dc-link voltage,
                     battery current; sampled at the control rate
  slow  (n, 6, 200)  NTC temperatures (3), coolant inlet, torque command,
                     coolant outlet; 20 Hz over the last 10 s
  feat  (n, F)       scalar features with a tier label per feature
Tier M: production drive sensors. Tier E: adds battery-current and coolant-
outlet sensors. Tier S: adds on-state voltage sensing of every switch.
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, scipy.io as sio
from scipy.signal import butter, lfilter, lfilter_zi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import devdata as dd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSES = ['healthy', 'gate_open', 'rds_aging', 'cooling_degradation']

DEFAULT = dict(
    seed=2026, win_end=0.024, win_len=0.018, win_mode='end', onset_delta=0.0, n_slow=200,
    scheme='sync', aaf_fc=80e3, aaf_order=1,
    i_gain_sd=0.003, i_off_sd=0.3, i_noise=0.4, i_range=1000.0, adc_bits=12,
    v_gain_sd=0.003, v_noise=0.5, v_range=1000.0,
    idc_gain_sd=0.005, idc_off_sd=0.5, idc_noise=0.3,
    ntc_node=3, ntc_tau=0.5, ntc_off_sd=0.7, ntc_noise=0.05, ntc_lsb=0.1,
    cool_off_sd=1.0, cool_noise=0.05, cool_lsb=0.1,
    vds_off_sd=0.005, vds_gain_sd=0.01, vds_noise=0.003, vds_lsb=0.001, vds_clamp=4.0,
    rbase_sd=0.01, emi_amp=0.0, noise_scale=1.0, offset_scale=1.0, obs_flow=10.0, rand_degrade=0.0, vds_rev_thr=1.8, therm_scale=1.0)


def quantize(x, lsb):
    return np.round(x / lsb) * lsb


def lowpass(x, fs, fc, order):
    if fc is None or fc <= 0:
        return x
    b, a = butter(order, fc / (fs / 2))
    zi = lfilter_zi(b, a)
    y = np.empty_like(x, dtype=np.float64)
    for k in range(x.shape[1]):
        y[:, k], _ = lfilter(b, a, x[:, k].astype(np.float64), zi=zi * x[0, k])
    return y


def sensor_draws(cfg, sid):
    """Per-unit sensor errors: fixed for one scenario (one inverter unit)."""
    rng = np.random.default_rng([cfg['seed'], int(sid)])
    o = cfg['offset_scale']
    clip = lambda x, c: np.clip(x, -c, c)
    d = dict(
        i_gain=clip(rng.normal(0, cfg['i_gain_sd'], 3), 3 * cfg['i_gain_sd']) * o,
        i_off=clip(rng.normal(0, cfg['i_off_sd'], 3), 3 * cfg['i_off_sd']) * o,
        v_gain=clip(rng.normal(0, cfg['v_gain_sd']), 3 * cfg['v_gain_sd']) * o,
        idc_gain=clip(rng.normal(0, cfg['idc_gain_sd']), 3 * cfg['idc_gain_sd']) * o,
        idc_off=clip(rng.normal(0, cfg['idc_off_sd']), 3 * cfg['idc_off_sd']) * o,
        ntc_off=clip(rng.normal(0, cfg['ntc_off_sd'], 3), 3 * cfg['ntc_off_sd']) * o,
        cool_off=clip(rng.normal(0, cfg['cool_off_sd'], 2), 3 * cfg['cool_off_sd']) * o,
        vds_off=clip(rng.normal(0, cfg['vds_off_sd'], 6), 3 * cfg['vds_off_sd']) * o,
        vds_gain=clip(rng.normal(0, cfg['vds_gain_sd'], 6), 3 * cfg['vds_gain_sd']) * o,
        rbase_err=clip(rng.normal(0, cfg['rbase_sd'], 3), 3 * cfg['rbase_sd']) * o)
    return d, rng


def fast_window(rec, row, cfg, dr, rng):
    """Measured fast-rate signals of the diagnosis window."""
    c, h = rec['c'], rec['h']
    fs_h = float(h.fs); ns = cfg['noise_scale']
    fsw = float(row.fsw); tsc = 1.0 / (2 * fsw)
    t_h = np.arange(h.iabc.shape[0]) / fs_h
    i_f = lowpass(np.asarray(h.iabc), fs_h, cfg['aaf_fc'], cfg['aaf_order'])
    v_f = lowpass(np.asarray(h.vdc)[:, None], fs_h, cfg['aaf_fc'], cfg['aaf_order'])[:, 0]
    # window position: 'end' = fixed end time; 'random' = random end time (at least 1 ms
    # after the onset for gate faults); 'randlog' = random with log-uniform fault
    # exposure; 'onset' = end at onset + onset_delta
    onset = float(row.gate_onset) if int(row.gate_switch) > 0 else None
    t_end = cfg['win_end']
    if cfg['win_mode'] == 'random':
        lo = 0.004 + cfg['win_len'] if onset is None else max(0.004 + cfg['win_len'], onset + 0.001)
        t_end = lo + (cfg['win_end'] - lo) * rng.random()
    elif cfg['win_mode'] == 'randlog':     # as 'random', but the fault exposure of gate faults is log-uniform from 0.2 ms
        lo = 0.004 + cfg['win_len']
        if onset is None:
            t_end = lo + (cfg['win_end'] - lo) * rng.random()
        else:
            d = np.exp(rng.uniform(np.log(2e-4), np.log(max(cfg['win_end'] - onset, 3e-4))))
            t_end = min(max(onset + d, lo), cfg['win_end'])
    elif cfg['win_mode'] == 'onset' and onset is not None:
        t_end = onset + cfg['onset_delta']
        if t_end - cfg['win_len'] < 0.004 - 1e-9 or t_end > float(row.t_stop) + 1e-9:
            return None
    win_start = t_end - cfg['win_len']
    k0 = int(round(win_start / tsc)); n = int(round(cfg['win_len'] / tsc))
    kk = np.arange(k0, k0 + n)
    if cfg['scheme'] == 'sync':            # carrier-synchronous, at the control rate
        ts = kk * tsc
    else:                                   # free-running ADC at a fixed rate
        fs_adc = float(cfg['scheme'].split('_')[1])
        ts = win_start + np.arange(int(round(cfg['win_len'] * fs_adc))) / fs_adc
    i_s = np.stack([np.interp(ts, t_h, i_f[:, p]) for p in range(3)], 1)
    v_s = np.interp(ts, t_h, v_f)
    if cfg['emi_amp'] > 0:                  # switching-edge coupled disturbance
        i_s = i_s + cfg['emi_amp'] * rng.standard_t(3, size=i_s.shape) * (rng.random(i_s.shape) < 0.15)
    lsb_i = cfg['i_range'] / 2 ** cfg['adc_bits']; lsb_v = cfg['v_range'] / 2 ** cfg['adc_bits']
    i_m = quantize(i_s * (1 + dr['i_gain']) + dr['i_off'] + ns * cfg['i_noise'] * rng.standard_normal(i_s.shape), lsb_i)
    v_m = quantize(v_s * (1 + dr['v_gain']) + ns * cfg['v_noise'] * rng.standard_normal(v_s.shape), lsb_v)
    tc = np.asarray(c.t, dtype=np.float64)
    vref = np.stack([np.interp(ts, tc, np.asarray(c.vref)[:, p]) for p in range(3)], 1) if cfg['scheme'] != 'sync' \
        else np.asarray(c.vref)[kk].astype(np.float64)
    idc = np.interp(ts, tc, np.asarray(c.idc))
    idc_m = quantize(idc * (1 + dr['idc_gain']) + dr['idc_off'] + ns * cfg['idc_noise'] * rng.standard_normal(idc.shape), lsb_i)
    out = dict(ts=ts, i=i_m, vref=vref, vdc=v_m, idc=idc_m, kk=kk, tsc=tsc)
    # on-state voltage sensing (tier S): the controller samples vds of the devices
    # that are commanded on at each carrier extremum
    vds = np.asarray(c.vds)[kk].astype(np.float64); isw = np.asarray(c.isw)[kk].astype(np.float64)
    vds_m = np.clip(vds, -cfg['vds_clamp'], cfg['vds_clamp']) * (1 + dr['vds_gain']) + dr['vds_off'] \
        + ns * cfg['vds_noise'] * rng.standard_normal(vds.shape)
    out['vds'] = quantize(vds_m, cfg['vds_lsb']); out['isw_true'] = isw; out['vds_true'] = vds
    i_ctrl = np.asarray(c.iabc)[kk].astype(np.float64)
    out['i_ctrl'] = quantize(i_ctrl * (1 + dr['i_gain']) + dr['i_off'] + ns * cfg['i_noise'] * rng.standard_normal(i_ctrl.shape), lsb_i)
    return out


def slow_window(rec, row, cfg, dr, rng):
    """Measured 20-Hz signals of the last 10 s (degC, N*m)."""
    s, meta = rec['slow'], rec['meta']
    x = np.asarray(s.x, dtype=np.float64); dt = 0.05; ns = cfg['noise_scale']
    node = cfg['ntc_node'] - 1
    leg = np.stack([0.5 * (x[:, 8 * k + node] + x[:, 8 * k + 4 + node]) for k in range(3)], 1)
    al = 1 - np.exp(-dt / cfg['ntc_tau']) if cfg['ntc_tau'] > 0 else 1.0
    y = np.empty_like(leg); y[0] = leg[0]
    for k in range(1, leg.shape[0]):
        y[k] = y[k - 1] + al * (leg[k] - y[k - 1])
    n = cfg['n_slow']
    t_in_k = float(meta.scn.coolant_K); ts = cfg['therm_scale']   # ts != 1: relative error of the thermal trajectory model
    ntc = t_in_k + ts * (y[-n:] - t_in_k) - 273.15
    ntc_m = quantize(ntc + dr['ntc_off'] + ns * cfg['ntc_noise'] * rng.standard_normal(ntc.shape), cfg['ntc_lsb'])
    t_in = float(meta.scn.coolant_K) - 273.15
    r4 = np.asarray(meta.th_R)[:, 3]; w = float(meta.fluid_W_per_K)
    tf_c = np.asarray(s.Tf, dtype=np.float64)[:, 2]
    q = (x[:, 4 * 4 + 3] - tf_c) / r4[4] + (x[:, 5 * 4 + 3] - tf_c) / r4[5]
    t_out = t_in_k + ts * ((tf_c + q / w)[-n:] - t_in_k) - 273.15
    cin = quantize(t_in + dr['cool_off'][0] + ns * cfg['cool_noise'] * rng.standard_normal(n), cfg['cool_lsb'])
    cout = quantize(t_out + dr['cool_off'][1] + ns * cfg['cool_noise'] * rng.standard_normal(n), cfg['cool_lsb'])
    tq = np.asarray(s.torque, dtype=np.float64)[-n:]
    return np.stack([ntc_m[:, 0], ntc_m[:, 1], ntc_m[:, 2], cin, tq, cout], 0)


# ---- nominal thermal observer (runs in the controller; no fault knowledge) ----
_OBS = {}


def _observer_matrices(cfg):
    """Rise above coolant inlet of the four Cauer nodes of one switch position per
    leg (both positions of a leg carry the same mean loss), nominal flow, serial
    coolant path A -> B -> C. Returns the 50-ms transition matrices."""
    key = (cfg['obs_flow'],)
    if key in _OBS:
        return _OBS[key]
    from scipy.linalg import expm
    R = np.array(dd.CAUER_R); C = np.array(dd.CAUER_C); W = dd.FLUID_W_PER_K_LPM * cfg['obs_flow']
    n = 12; A = np.zeros((n, n)); B = np.zeros((n, 3)); G = np.zeros((3, n)); qx = np.zeros((3, n))
    for leg in range(3):
        G[leg] = 2 * qx[:leg].sum(0) / W                    # local fluid rise from upstream legs
        qx[leg] = -G[leg] / R[3]; qx[leg, 4 * leg + 3] += 1 / R[3]
    for leg in range(3):
        o = 4 * leg
        for k in range(3):
            A[o + k, o + k] -= 1 / (R[k] * C[k]); A[o + k, o + k + 1] += 1 / (R[k] * C[k])
            A[o + k + 1, o + k + 1] -= 1 / (R[k] * C[k + 1]); A[o + k + 1, o + k] += 1 / (R[k] * C[k + 1])
        A[o + 3] -= qx[leg] / C[3]; B[o, leg] = 1 / C[0]
    M = expm(np.block([[A, B], [np.zeros((3, n + 3))]]) * 0.05)
    out = dict(Phi=M[:n, :n], Gam=M[:n, n:], Ainv_B=-np.linalg.solve(A, B), qsum=2 * qx.sum(0) / W)
    _OBS[key] = out
    return out


def thermal_observer(sl, i_pk_end, vdc, fsw, cfg):
    """Predicted NTC rise (n,3) and coolant temperature rise (n,) of the nominal
    drive over the slow window, driven by the logged torque command. The current
    history follows the torque command through the torque constant, anchored at
    the measured current of the last sample."""
    ob = _observer_matrices(cfg); n = sl.shape[1]
    tq = sl[4]; kt = 1.5 * dd.N_POLE_PAIRS * dd.PM
    iq = np.abs((tq - tq[-1]) / kt + np.sign(tq[-1] if tq[-1] != 0 else 1.0) * i_pk_end)
    t_ntc = np.round(sl[0:3].mean(0)) + 273.15
    cache = {}; P = np.empty(n)
    for k in range(n):
        key = (round(float(iq[k]), 1), float(t_ntc[k]))
        if key not in cache:
            cache[key] = dd.nominal_device_loss(key[0], vdc, fsw, key[1], dead_time=1e-6)[0]
        P[k] = cache[key]
    x = ob['Ainv_B'] @ np.full(3, P[0])
    node = cfg['ntc_node'] - 1; al = 1 - np.exp(-0.05 / cfg['ntc_tau']) if cfg['ntc_tau'] > 0 else 1.0
    y = x[node::4].copy(); ntc = np.empty((n, 3)); fl = np.empty(n)
    for k in range(n):
        if k > 0:
            x = ob['Phi'] @ x + ob['Gam'] @ np.full(3, P[k - 1]); y = y + al * (x[node::4] - y)
        ntc[k] = y; fl[k] = ob['qsum'] @ x
    return ntc, fl, P


def features(fw, sl, row, cfg, dr):
    """Scalar features; returns values, names and tiers."""
    f, names, tiers = [], [], []

    def add(name, value, tier='M'):
        f.append(float(value)); names.append(name); tiers.append(tier)

    rpm, tq = float(row.rpm), float(row.torque)
    i, v, vdc = fw['i'], fw['vref'], fw['vdc']
    fs = 1.0 / np.mean(np.diff(fw['ts']))
    t1 = 60.0 / (abs(rpm) * dd.N_POLE_PAIRS)
    n_per = max(1, int(np.floor(i.shape[0] / (fs * t1))))
    m = min(i.shape[0], int(round(n_per * t1 * fs)))
    i, v, vdc_w = i[-m:], v[-m:], vdc[-m:]
    irms = np.sqrt(np.mean((i - i.mean(0)) ** 2, 0)); iref = max(irms.mean(), 1e-3)
    vrms = np.sqrt(np.mean((v - v.mean(0)) ** 2, 0)); vref = max(vrms.mean(), 1e-3)
    ia, ib = (2 * i[:, 0] - i[:, 1] - i[:, 2]) / 3, (i[:, 1] - i[:, 2]) / np.sqrt(3)
    va, vb = (2 * v[:, 0] - v[:, 1] - v[:, 2]) / 3, (v[:, 1] - v[:, 2]) / np.sqrt(3)
    imag, vmag = np.hypot(ia, ib), np.hypot(va, vb)
    p = 1.5 * (va * ia + vb * ib)
    add('speed_rpm', rpm); add('torque_cmd_Nm', tq); add('vdc_V', vdc_w.mean())
    add('i_rms_A', iref)
    for k, ph in enumerate('abc'): add(f'i_rms_ratio_{ph}', irms[k] / iref)
    for k, ph in enumerate('abc'): add(f'i_dc_ratio_{ph}', i[:, k].mean() / iref)
    for k, ph in enumerate('abc'): add(f'i_avg_norm_{ph}', i[:, k].mean() / max(np.abs(i[:, k]).mean(), 1e-3))
    for k, ph in enumerate('abc'): add(f'i_zero_frac_{ph}', np.mean(np.abs(i[:, k]) < 0.04 * np.sqrt(2) * iref))
    add('i_vec_mean_A', imag.mean()); add('i_vec_ripple', imag.std() / max(imag.mean(), 1e-3))
    add('i_zero_seq_ratio', np.sqrt(np.mean(i.sum(1) ** 2)) / iref)
    add('i_crest', np.abs(i - i.mean(0)).max() / (np.sqrt(2) * iref))
    for k, ph in enumerate('abc'): add(f'v_rms_ratio_{ph}', vrms[k] / vref)
    for k, ph in enumerate('abc'): add(f'v_dc_ratio_{ph}', v[:, k].mean() / vref)
    add('mod_index', vmag.mean() / (vdc_w.mean() / np.sqrt(3))); add('v_vec_ripple', vmag.std() / max(vmag.mean(), 1e-3))
    add('power_kW', p.mean() / 1e3); add('power_ripple', p.std() / max(abs(p.mean()), 1.0))
    add('power_factor', p.mean() / max(1.5 * np.sqrt(np.mean(vmag ** 2) * np.mean(imag ** 2)), 1e-3))
    add('z_apparent_ohm', vmag.mean() / max(imag.mean(), 1e-3))
    # thermal quantities at the end of the slow window
    ntc, cin, cout = sl[0:3, -1], sl[3, -1], sl[5, -1]
    rise = ntc - cin
    p_dev, tj_est = dd.nominal_device_loss(np.sqrt(2) * iref, vdc_w.mean(), float(row.fsw), ntc.mean() + 273.15,
                                           dead_time=1e-6)
    add('coolant_in_C', cin); add('loss_est_W', 6 * p_dev)
    for k, ph in enumerate('ABC'): add(f'ntc_rise_{ph}_K', rise[k])
    for k, ph in enumerate('ABC'): add(f'rth_est_{ph}', rise[k] / max(p_dev, 1.0))
    add('ntc_spread_K', rise.max() - rise.min())
    add('ntc_grad_CA', (rise[2] - rise[0]) / max(2 * p_dev, 1.0)); add('ntc_grad_BA', (rise[1] - rise[0]) / max(2 * p_dev, 1.0))
    mean_ntc = sl[0:3].mean(0)
    k2 = min(41, sl.shape[1]); span = 0.05 * (sl.shape[1] - 1)
    add('ntc_slope_2s', (mean_ntc[-1] - mean_ntc[-k2]) / (0.05 * (k2 - 1))); add('ntc_slope_win', (mean_ntc[-1] - mean_ntc[0]) / span)
    add('torque_change_2s', sl[4, -1] - sl[4, -k2]); add('torque_mean_win', sl[4].mean())
    # residuals of the nominal thermal observer over the last 2 s
    ntc_hat, fl_hat, _ = thermal_observer(sl, np.sqrt(2) * iref, vdc_w.mean(), float(row.fsw), cfg)
    meas = (sl[0:3] - sl[3:4]).T
    res = (meas - ntc_hat)[-k2:].mean(0); pred = np.maximum(ntc_hat[-k2:].mean(0), 0.5)
    for k, ph in enumerate('ABC'): add(f'obs_res_{ph}_K', res[k])
    for k, ph in enumerate('ABC'): add(f'obs_ratio_{ph}', meas[-k2:, k].mean() / pred[k])
    add('obs_res_mean_K', res.mean()); add('obs_ratio_mean', meas[-k2:].mean() / pred.mean())
    add('obs_res_drift_K', (meas - ntc_hat)[-k2:].mean() - (meas - ntc_hat)[:k2].mean())
    add('obs_res_rms_K', np.sqrt(np.mean((meas - ntc_hat).mean(1) ** 2)))
    # offset-free thermal gain: slope of the measured against the predicted NTC rise
    # over the window (only informative when the load changed within the window)
    exc = ntc_hat.std(0); gain = np.ones(3)
    for k in range(3):
        if exc[k] > 0.15:
            pc = ntc_hat[:, k] - ntc_hat[:, k].mean()
            gain[k] = np.sum(pc * (meas[:, k] - meas[:, k].mean())) / np.sum(pc * pc)
    for k, ph in enumerate('ABC'): add(f'obs_gain_{ph}', gain[k])
    add('obs_gain_mean', gain.mean()); add('obs_excitation_K', exc.mean())
    # tier E: battery current and coolant outlet temperature
    idc = fw['idc'][-m:]
    add('idc_A', idc.mean(), 'E'); add('pdc_kW', idc.mean() * vdc_w.mean() / 1e3, 'E')
    add('pdc_minus_pac_kW', idc.mean() * vdc_w.mean() / 1e3 - p.mean() / 1e3, 'E')
    add('coolant_dT_K', cout - cin, 'E'); add('coolant_dT_per_kW', (cout - cin) / max(6 * p_dev / 1e3, 1e-2), 'E')
    dT = (sl[5] - sl[3])[-k2:].mean(); dT_hat = max(fl_hat[-k2:].mean(), 0.2)
    add('obs_cout_res_K', dT - dT_hat, 'E'); add('obs_cout_ratio', dT / dT_hat, 'E')
    # tier S: on-state resistance of every switch from vds,on sensing
    kk = fw['kk']; vds, ic = fw['vds'], fw['i_ctrl']
    par_low = int(np.median(np.abs(fw['vds_true'][kk % 2 == 0][:, 1::2])) < np.median(np.abs(fw['vds_true'][kk % 2 == 1][:, 1::2])))
    ratio_abs, ratio_rel, desat, rev = [], [], [], []
    for d in range(6):
        leg, upper = d // 2, d % 2 == 0
        even_on = (par_low == 1) != upper     # lower devices on at even samples if par_low
        sel = (kk % 2 == 0) if even_on else (kk % 2 == 1)
        cur = ic[sel, leg] * (1 if upper else -1); vd = vds[sel, d]
        sat = np.abs(vd) > cfg['vds_clamp'] - 0.5
        ok = (~sat) & (np.abs(cur) > 15)
        r = np.sum(vd[ok] * cur[ok]) / max(np.sum(cur[ok] ** 2), 1e-6) if ok.sum() > 8 else np.nan
        rn = r / dd.rds_nominal(np.clip(tj_est, dd.TJR[0], dd.TJR[-1]), 0.9 * np.sqrt(2) * iref) if np.isfinite(r) else np.nan
        base = float(np.asarray(row.rds_base)[leg]) * (1 + dr['rbase_err'][leg])
        ratio_abs.append(rn); ratio_rel.append(rn / base if np.isfinite(rn) else np.nan)
        desat.append(sat.mean())
        rev.append(np.mean(vd < -cfg['vds_rev_thr']))   # body-diode conduction although the switch is commanded on
    for d, tag in enumerate(['Au', 'Al', 'Bu', 'Bl', 'Cu', 'Cl']): add(f'ron_ratio_{tag}', np.nan_to_num(ratio_abs[d], nan=1.0), 'S')
    for d, tag in enumerate(['Au', 'Al', 'Bu', 'Bl', 'Cu', 'Cl']): add(f'ron_rel_{tag}', np.nan_to_num(ratio_rel[d], nan=1.0), 'S')
    for d, tag in enumerate(['Au', 'Al', 'Bu', 'Bl', 'Cu', 'Cl']): add(f'desat_frac_{tag}', desat[d], 'S')
    for d, tag in enumerate(['Au', 'Al', 'Bu', 'Bl', 'Cu', 'Cl']): add(f'vds_rev_frac_{tag}', rev[d], 'S')
    return np.array(f, dtype=np.float32), names, tiers, np.concatenate([ntc_hat.T, fl_hat[None]], 0)


def resample_rows(x, n):
    if x.shape[0] == n:
        return x
    src = np.linspace(0, 1, x.shape[0]); dst = np.linspace(0, 1, n)
    return np.stack([np.interp(dst, src, x[:, k]) for k in range(x.shape[1])], 1)


def build(set_name, cfg, tag, manifest):
    rows = manifest[manifest['set'] == set_name]
    fast, slow, feat, ids = [], [], [], []
    names = tiers = None
    for row in rows.itertuples():
        path = os.path.join(ROOT, 'data', 'raw', set_name, f's{row.id:05d}.mat')
        if not os.path.isfile(path):
            continue
        rec = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
        row = row._replace(rds_base=np.array([row.rds_base_A, row.rds_base_B, row.rds_base_C])) if hasattr(row, '_replace') else row
        c2 = cfg
        if cfg['rand_degrade'] > 0:              # per-record sensor degradation (augmented training population)
            r2 = np.random.default_rng([cfg['seed'], int(row.id), 7])
            c2 = dict(cfg, noise_scale=1 + 3 * r2.random(), offset_scale=1 + 2 * r2.random(),
                      emi_amp=15 * r2.random() * float(r2.random() < 0.7))
        dr, rng = sensor_draws(c2, row.id)
        fw = fast_window(rec, row, c2, dr, rng)
        if fw is None:
            continue
        sl = slow_window(rec, row, c2, dr, rng)
        fv, names, tiers, obs = features(fw, sl, row, c2, dr)
        sl = np.concatenate([sl, obs], 0)        # + predicted NTC rise A B C and coolant rise (nominal observer)
        n_out = int(round(cfg['win_len'] * 30e3)) if cfg['scheme'] == 'sync' else fw['i'].shape[0]
        chan = np.concatenate([fw['i'], fw['vref'], fw['vdc'][:, None], fw['idc'][:, None]], 1)
        vds = fw['vds'][np.round(np.linspace(0, fw['vds'].shape[0] - 1, n_out)).astype(int)]   # control-rate samples, nearest
        fast.append(np.concatenate([resample_rows(chan, n_out), vds], 1).T.astype(np.float32))
        slow.append(sl.astype(np.float32)); feat.append(fv); ids.append(row.id)
    if not ids:
        return 0
    out = os.path.join(ROOT, 'data', 'ds', tag); os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, set_name + '.npz'), fast=np.stack(fast), slow=np.stack(slow),
                        feat=np.stack(feat), ids=np.array(ids), feat_names=np.array(names), feat_tiers=np.array(tiers))
    with open(os.path.join(out, 'config.json'), 'w') as fh:
        json.dump(cfg, fh, indent=1)
    return len(ids)


def load_manifest():
    m = pd.read_csv(os.path.join(ROOT, 'data', 'manifest_v3.csv'))
    m['rds_base'] = list(zip(m.rds_base_A, m.rds_base_B, m.rds_base_C))
    return m


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='base'); ap.add_argument('--sets', nargs='*', default=None)
    ap.add_argument('--set', action='append', default=[], help='override, e.g. --set noise_scale=3')
    a = ap.parse_args()
    cfg = dict(DEFAULT)
    for kv in a.set:
        k, v = kv.split('='); cfg[k] = v if isinstance(DEFAULT[k], str) else type(DEFAULT[k])(float(v))
    man = load_manifest()
    for s in (a.sets or sorted(man['set'].unique())):
        print(s, build(s, cfg, a.tag, man), flush=True)
