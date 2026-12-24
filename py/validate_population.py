"""Population-level self-consistency audit of the generated benchmark (reviewer item: model validation).
For every non-gate-open record: (i) period-mean Simscape junction temperature against the reduced-order
thermal history end state, (ii) simulated against analytical device loss, (iii) torque tracking,
(iv) phase-current THD from the 500 kHz record. Writes results/tables/validation_population.csv and a summary.
Usage: python validate_population.py [sets ...]"""
import sys, os, glob, json, numpy as np, pandas as pd, scipy.io as sio

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def thd(i, fs, f1):
    n = int(round(np.floor(len(i) / fs * f1) / f1 * fs))          # whole number of fundamental periods
    if n < 16: return np.nan
    x = i[-n:] - i[-n:].mean(); X = np.abs(np.fft.rfft(x)) / n * 2
    k1 = int(round(n / fs * f1)); a1 = X[k1]
    if a1 < 1.0: return np.nan
    return float(np.sqrt(max((X[1:] ** 2).sum() - a1 ** 2, 0)) / a1)


def audit(sets):
    man = pd.read_csv(os.path.join(R, 'data', 'manifest_v3.csv')).set_index('id'); rows = []
    for s in sets:
        for p in sorted(glob.glob(os.path.join(R, 'data', 'raw', s, 's*.mat'))):
            i = int(os.path.basename(p)[1:6]); m = man.loc[i]
            r = sio.loadmat(p, squeeze_me=True, struct_as_record=False)
            th, c, h, meta, slow = r['th'], r['c'], r['h'], r['meta'], r['slow']
            t = np.asarray(th.t); Tj = np.asarray(th.Tj); T0 = np.asarray(slow.T0); f_el = m['rpm'] / 60 * 6
            row = dict(id=i, set=s, label=m['label'], rpm=m['rpm'], tj_max_C=float(meta.tj_max_C), tripped=int(meta.tripped),
                       loss_W=float(np.sum(meta.loss_ana_W)), loss_err_pct=float(meta.loss_tot_err_pct),
                       loss_err_W=float(np.sum(meta.loss_sim_W) - np.sum(meta.loss_ana_W)), wall_s=float(meta.wall_s))
            if m['label'] != 'gate_open':
                nper = int(np.floor((t[-1] - 0.004) * f_el))
                if nper >= 1:
                    k = t >= t[-1] - nper / f_el; sim = Tj[k].mean(0); rom = T0[:, 0]
                    rise = float(np.max(rom) - (m['coolant_C'] + 273.15))
                    row.update(tj_err_max_K=float(np.abs(sim - rom).max()), tj_err_mean_K=float((sim - rom).mean()), tj_rise_K=rise,
                               tj_ripple_K=float((Tj[k].max(0) - Tj[k].min(0)).max()))
                tq = np.asarray(c.torque); tc = np.asarray(slow.torque)[-1]
                row.update(torque_cmd=float(tc), torque_err_Nm=float(tq[len(tq) // 2:].mean() - tc))
                ih = np.asarray(h.iabc); row['thd_i'] = float(np.nanmean([thd(ih[:, q], float(h.fs), f_el) for q in range(3)]))
                row['i_pk_A'] = float(np.abs(ih).max())
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    sets = sys.argv[1:] or ['dev', 'blind']
    df = audit(sets); out = os.path.join(R, 'results', 'tables'); os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, 'validation_population.csv'), index=False)
    ng = df[df.label != 'gate_open']; q = lambda x, p: float(np.nanquantile(x, p))
    rel = ng.tj_err_max_K / ng.tj_rise_K.abs().clip(lower=1)
    S = dict(n_total=len(df), n_nongate=len(ng), n_tripped=int(df.tripped.sum()),
             tj_err_max_K=dict(median=q(ng.tj_err_max_K, .5), p95=q(ng.tj_err_max_K, .95), max=float(ng.tj_err_max_K.max())),
             tj_err_bias_K=float(ng.tj_err_mean_K.mean()), tj_err_rel=dict(median=q(rel, .5), p95=q(rel, .95)),
             tj_ripple_K=dict(median=q(ng.tj_ripple_K, .5), max=float(ng.tj_ripple_K.max())),
             tj_max_C=dict(median=q(df.tj_max_C, .5), p95=q(df.tj_max_C, .95), max=float(df.tj_max_C.max())),
             loss_err_pct_abs=dict(median=q(ng.loss_err_pct.abs(), .5), p95=q(ng.loss_err_pct.abs(), .95), max=float(ng.loss_err_pct.abs().max())),
             loss_err_W_abs=dict(median=q(ng.loss_err_W.abs(), .5), p95=q(ng.loss_err_W.abs(), .95), max=float(ng.loss_err_W.abs().max())),
             loss_err_pct_abs_above_200W=dict(n=int((ng.loss_W > 200).sum()), median=q(ng.loss_err_pct[ng.loss_W > 200].abs(), .5),
                                              p95=q(ng.loss_err_pct[ng.loss_W > 200].abs(), .95), max=float(ng.loss_err_pct[ng.loss_W > 200].abs().max())),
             torque_err_Nm_abs=dict(median=q(ng.torque_err_Nm.abs(), .5), p95=q(ng.torque_err_Nm.abs(), .95), max=float(ng.torque_err_Nm.abs().max())),
             thd_i=dict(median=q(ng.thd_i, .5), p95=q(ng.thd_i, .95)), wall_s_median=q(df.wall_s, .5))
    json.dump(S, open(os.path.join(out, 'validation_population.json'), 'w'), indent=1)
    print(json.dumps(S, indent=1))
