"""Device data of the v3 benchmark (mirror of model/v3_device_data.m) and the
nominal loss estimate that a drive controller can evaluate from measured
quantities (datasheet model, nominal on-resistance)."""
import numpy as np

N_POLE_PAIRS = 6
PM = 0.1
TJR = 273.15 + np.array([25, 50, 75, 100, 125, 150, 175.0])
RDS_T = 1e-3 * np.array([2.75, 2.92, 3.18, 3.55, 4.00, 4.55, 5.20])
TJE = 273.15 + np.array([25, 125, 150, 175.0])
I_TBL = np.array([0, 50, 100, 200, 300, 400, 500, 600, 700, 800.0])
_eon125 = np.array([0, 3.17, 5.49, 10.24, 14.95, 19.52, 23.91, 28.23, 32.67, 37.50])
_eon150 = np.array([0, 3.23, 5.62, 10.52, 15.40, 20.17, 24.75, 29.15, 33.40, 37.60])
_eoff125 = np.array([0, 1.01, 2.73, 7.08, 12.26, 17.95, 24.02, 30.42, 37.39, 45.17])
_eoff150 = np.array([0, 1.02, 2.76, 7.22, 12.50, 18.21, 24.19, 30.48, 37.42, 45.44])
_erec125 = np.array([0, 0.63, 1.09, 2.10, 3.04, 3.83, 4.51, 5.13, 5.71, 6.28])
_erec150 = np.array([0, 0.71, 1.26, 2.43, 3.55, 4.48, 5.25, 5.92, 6.54, 7.15])
EON = 1e-3 * np.vstack([_eon125 * (19.48 / 19.85), _eon125, _eon150, 2 * _eon150 - _eon125])
EOFF = 1e-3 * np.vstack([_eoff125 * (17.61 / 17.95), _eoff125, _eoff150, 2 * _eoff150 - _eoff125])
EREC = 1e-3 * np.vstack([_erec125 * (1.4 / 4.1), _erec125, _erec150, 2 * _erec150 - _erec125])
VOFF = 600.0
DIODE_VF, DIODE_RON = 2.6, 4.5e-3
R_JUNCTION_TO_NTC = 0.023208 + 0.037038     # Cauer R1 + R2 (K/W), junction to node 3
CAUER_R = (0.023208, 0.037038, 0.031182, 0.0088726)      # K/W, nominal flow (10 dm^3/min)
CAUER_C = (0.33528, 0.86188, 8.2639, 117.6)              # J/K
FLUID_W_PER_K_LPM = 1050 * 3400 / 60000                  # W/K per dm^3/min (50/50 water-glycol)


def rds_nominal(tj_k, i_abs=400.0):
    """Nominal on-resistance (Ohm) at junction temperature tj_k (K)."""
    return np.interp(tj_k, TJR, RDS_T) * (1 + 9.2e-5 * (np.asarray(i_abs) - 400.0))


def _e_tbl(tbl, tj_k, i_abs):
    lo = np.interp(i_abs, I_TBL, tbl[0]); a = np.interp(i_abs, I_TBL, tbl[1])
    b = np.interp(i_abs, I_TBL, tbl[2]); hi = np.interp(i_abs, I_TBL, tbl[3])
    t = np.clip(tj_k, TJE[0], TJE[-1])
    if t <= TJE[1]:
        w = (t - TJE[0]) / (TJE[1] - TJE[0]); return lo + w * (a - lo)
    if t <= TJE[2]:
        w = (t - TJE[1]) / (TJE[2] - TJE[1]); return a + w * (b - a)
    w = (t - TJE[2]) / (TJE[3] - TJE[2]); return b + w * (hi - b)


_PSI = np.linspace(0, 2 * np.pi, 360, endpoint=False)


def nominal_device_loss(i_pk, vdc, fsw, t_ntc_k, dead_time=1e-6, n_iter=3):
    """Loss of one switch position (W) for a sinusoidal phase current of peak
    value i_pk, from the datasheet model with nominal on-resistance. The
    junction temperature is estimated from the NTC reading."""
    a = np.abs(i_pk * np.cos(_PSI)); hard = np.cos(_PSI) > 0
    tj = float(t_ntc_k); p = 0.0
    for _ in range(n_iter):
        r = rds_nominal(np.clip(tj, TJR[0], TJR[-1]), a)
        p_cond = 0.5 * np.mean(r * a * a)
        p_sw = fsw * vdc / VOFF * (np.mean((_e_tbl(EON, tj, a) + _e_tbl(EOFF, tj, a)) * hard)
                                   + np.mean(_e_tbl(EREC, tj, a) * ~hard))
        p_dio = np.mean(~hard * 2 * dead_time * fsw * (DIODE_VF * a + DIODE_RON * a * a))
        p = p_cond + p_sw + p_dio
        tj = t_ntc_k + p * R_JUNCTION_TO_NTC
    return p, tj
