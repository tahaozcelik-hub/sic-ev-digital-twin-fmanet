"""Comparison of the device model with the datasheet points it was built from
(Infineon FS03MR12A6MA1B, Rev. 1.00): tabulated values at 400 A, the transient
thermal impedance curve and the junction-to-fluid resistance versus flow.
Writes results/tables/validation_datasheet.csv/.json."""
import json, os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'py'))
import devdata as D  # noqa: E402
rows = []


def add(group, quantity, cond, ref, model, unit):
    rows.append(dict(group=group, quantity=quantity, condition=cond, datasheet=ref, model=model, unit=unit,
                     err_pct=100 * (model - ref) / ref if ref else np.nan))


# 1) tabulated electrical values (Table 4): 400 A, VGS = 15 V; 600 V, RG = 5.1 Ohm
for tc, r in ((25, 2.75), (125, 4.00), (150, 4.55)):
    add('conduction', 'RDS(on)', f'{tc} degC, 400 A', r, 1e3 * float(D.rds_nominal(273.15 + tc, 400.0)), 'mOhm')
for tc, eon, eoff, erec in ((25, 19.48, 17.61, 1.4), (125, 19.85, 17.95, 4.1), (150, 20.16, 18.21, 4.7)):
    tk = 273.15 + tc
    add('switching', 'Eon', f'{tc} degC, 400 A, 600 V', eon, 1e3 * float(D._e_tbl(D.EON, tk, 400.0)), 'mJ')
    add('switching', 'Eoff', f'{tc} degC, 400 A, 600 V', eoff, 1e3 * float(D._e_tbl(D.EOFF, tk, 400.0)), 'mJ')
    add('switching', 'Erec', f'{tc} degC, 400 A, 600 V', erec, 1e3 * float(D._e_tbl(D.EREC, tk, 400.0)), 'mJ')
    add('switching', 'Eon+Eoff+Erec', f'{tc} degC, 400 A, 600 V', eon + eoff + erec,
        1e3 * float(D._e_tbl(D.EON, tk, 400.0) + D._e_tbl(D.EOFF, tk, 400.0) + D._e_tbl(D.EREC, tk, 400.0)), 'mJ')
# body diode: 4.42 V at 400 A, 25 degC
add('diode', 'VSD', '25 degC, 400 A', 4.42, D.DIODE_VF + D.DIODE_RON * 400, 'V')

# 2) transient thermal impedance: datasheet curve points, Foster sum, Cauer ladder of the model
FR = np.array([0.0101, 0.0372, 0.036, 0.017]); FT = np.array([0.0053, 0.04, 0.2723, 1.1569])
R = np.array(D.CAUER_R); C = np.array(D.CAUER_C)
A = np.zeros((4, 4))
for k in range(4):
    if k > 0:
        A[k, k - 1] += 1 / (R[k - 1] * C[k]); A[k, k] -= 1 / (R[k - 1] * C[k])
    A[k, k] -= 1 / (R[k] * C[k])
    if k < 3:
        A[k, k + 1] += 1 / (R[k] * C[k])
B = np.zeros(4); B[0] = 1 / C[0]
w, V = np.linalg.eig(A); Vi = np.linalg.inv(V)


def zth_cauer(t):
    # step response of node 1 for 1 W into node 1: x(t) = A^-1 (e^{At} - I) B
    e = (V * np.exp(w * t)) @ Vi
    return float(np.real(np.linalg.solve(A, (e - np.eye(4)) @ B))[0])


def zth_foster(t):
    return float(np.sum(FR * (1 - np.exp(-t / FT))))


for t, curve in ((1e-3, 0.0028), (1e-2, 0.0182), (0.1, 0.0567), (1.0, 0.0921), (10.0, 0.1002)):
    add('zth', 'Zth(t) Cauer model', f't = {t:g} s, 10 dm3/min', curve, zth_cauer(t), 'K/W')
tt = np.logspace(-4, 1.5, 400)
dz = np.array([zth_cauer(t) - zth_foster(t) for t in tt])

# 3) junction-to-fluid resistance versus coolant flow (digitised curve, 4 ... 14 dm3/min)
Q = np.array([4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14.0])
RQ = np.array([0.112, 0.1089, 0.1065, 0.1045, 0.1028, 0.1014, 0.1002, 0.0992, 0.0983, 0.0976, 0.0970])
fit = 0.0700 + 0.0692 * Q ** -0.359
for q, r, f in zip(Q, RQ, fit):
    add('rth_flow', 'RthJF', f'{q:g} dm3/min', r, f, 'K/W')

df = pd.DataFrame(rows); out = os.path.join(ROOT, 'results', 'tables'); os.makedirs(out, exist_ok=True)
df.to_csv(os.path.join(out, 'validation_datasheet.csv'), index=False)
s = dict(cauer_vs_foster_max_abs_K_per_W=float(np.max(np.abs(dz))), cauer_vs_foster_max_rel=float(np.max(np.abs(dz)) / FR.sum()),
         cauer_sum_R=float(R.sum()), foster_sum_R=float(FR.sum()),
         rth_flow_fit_max_err_pct=float(np.max(np.abs(100 * (fit - RQ) / RQ))),
         rth_flow_extrapolated={f'{q:g}': float(0.0700 + 0.0692 * q ** -0.359) for q in (0.8, 1, 2, 2.4, 3, 4)},
         switching_err_pct_max={g: float(df[(df.quantity == g)].err_pct.abs().max()) for g in ('Eon', 'Eoff', 'Erec', 'Eon+Eoff+Erec')},
         zth_curve_err_pct_max=float(df[df.group == 'zth'].err_pct.abs().max()))
json.dump(s, open(os.path.join(out, 'validation_datasheet.json'), 'w'), indent=1)
print(df.round(4).to_string()); print(json.dumps(s, indent=1))
