"""Device-level temperature statistics of the benchmark (reviewer items on per-switch temperatures and coupling).
Per record: period-mean junction temperature of the six switches (order Au Al Bu Bl Cu Cl), upper/lower
difference inside a leg, spread between legs (series coolant path A->B->C), junction-to-NTC-node gap and
junction ripple. For gate-open records: change of the faulted and the complementary switch after the onset.
Usage: python device_temps.py [sets ...]  -> results/tables/device_temps*.csv"""
import sys, os, glob, numpy as np, pandas as pd, scipy.io as sio

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if __name__ == '__main__':
    sets = sys.argv[1:] or ['dev', 'blind']
    man = pd.read_csv(os.path.join(R, 'data', 'manifest_v3.csv')).set_index('id'); rows = []
    for s in sets:
        for p in sorted(glob.glob(os.path.join(R, 'data', 'raw', s, 's*.mat'))):
            i = int(os.path.basename(p)[1:6]); m = man.loc[i]
            r = sio.loadmat(p, squeeze_me=True, struct_as_record=False); th = r['th']
            t = np.asarray(th.t, float); Tj = np.asarray(th.Tj, float); Tn3 = np.asarray(th.Tn3, float)
            cool = m['coolant_C'] + 273.15; f_el = m['rpm'] / 60 * 6
            row = dict(id=i, set=s, label=m['label'], rpm=m['rpm'], torque=m['torque'], flow=m['flow_lpm'],
                       loss_W=float(np.sum(r['meta'].loss_ana_W)))
            if m['label'] == 'gate_open':
                g = int(m['gate_switch']) - 1; comp = g + 1 if g % 2 == 0 else g - 1; on = float(m['gate_onset'])
                k0 = np.searchsorted(t, on) - 1; dt = t[-1] - on
                other = [q for q in range(6) if q not in (g, comp)]
                row.update(t_after_ms=dt * 1e3, d_fault_K=Tj[-1, g] - Tj[k0, g], d_comp_K=Tj[-1, comp] - Tj[k0, comp],
                           d_other_K=float(np.mean(Tj[-1, other] - Tj[k0, other])), intermittent=bool(m['fault_duty'] < 1))
            else:
                nper = int(np.floor((t[-1] - 0.004) * f_el))
                if nper < 1: continue
                k = t >= t[-1] - nper / f_el - 1e-9; a = Tj[k].mean(0); n3 = Tn3[k].mean(0); leg = a.reshape(3, 2).mean(1)
                row.update(tj_mean_C=a.mean() - 273.15, tj_max_C=Tj[k].max() - 273.15, rise_K=a.mean() - cool,
                           ul_diff_K=float(np.abs(a.reshape(3, 2)[:, 0] - a.reshape(3, 2)[:, 1]).max()),
                           leg_spread_K=float(leg.max() - leg.min()), legC_minus_A_K=float(leg[2] - leg[0]),
                           j_to_ntc_K=float((a - n3).mean()), ripple_K=float((Tj[k].max(0) - Tj[k].min(0)).max()))
            rows.append(row)
    df = pd.DataFrame(rows); out = os.path.join(R, 'results', 'tables'); os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, 'device_temps.csv'), index=False)
    ng = df[df.label != 'gate_open']; cols = ['rise_K', 'tj_max_C', 'ul_diff_K', 'leg_spread_K', 'legC_minus_A_K', 'j_to_ntc_K', 'ripple_K']
    g = ng.groupby('label')[cols].agg(['median', lambda x: x.quantile(.95), 'max']).round(2)
    g.columns = [f'{a}_{b if isinstance(b, str) and b != "<lambda_0>" else "p95"}' for a, b in g.columns]
    g.to_csv(os.path.join(out, 'device_temps_summary.csv')); print(g.T.to_string())
    go = df[df.label == 'gate_open']
    if len(go):
        go = go.assign(bin=pd.cut(go.t_after_ms, [9, 12, 15, 18.5]))
        gg = go.groupby(['intermittent', 'bin'], observed=True)[['d_fault_K', 'd_comp_K', 'd_other_K']].agg(['median', 'min', 'max']).round(3)
        gg.to_csv(os.path.join(out, 'device_temps_gate.csv')); print(gg.to_string())
