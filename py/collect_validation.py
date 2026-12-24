"""Collect the MATLAB thermal validation runs (src/v3_validate_thermal.m, src/v3_validate_gate_thermal.m)
into results/tables/validation_thermal_steps.csv and validation_gate_thermal.csv."""
import glob, os, numpy as np, pandas as pd, scipy.io as sio
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = os.path.join(R, 'results', 'validation'); T = os.path.join(R, 'results', 'tables')


def scal(d, k):
    """Numeric scalar -> float, numeric array -> float array, anything else (structs) -> None."""
    v = np.atleast_1d(np.squeeze(d[k]))
    if v.dtype.kind not in 'fiub': return None
    return float(v[0]) if v.size == 1 else v.astype(float)


if __name__ == '__main__':
    rows = []
    for f in sorted(glob.glob(os.path.join(V, 'thermal_step_*.mat'))):
        d = sio.loadmat(f); row = dict(case=int(os.path.basename(f)[13:15]))
        for k in d:
            if k.startswith('__'): continue
            v = scal(d, k)
            if isinstance(v, float): row[k] = v
        s = sio.loadmat(f, squeeze_me=True, struct_as_record=False)['scn']
        row.update(rpm=float(s.rpm), torqueA=float(s.torque), flow=float(s.flow_lpm), rds_max=float(np.max(s.rds_scale)))
        rows.append(row)
    if rows:
        df = pd.DataFrame(rows); df.to_csv(os.path.join(T, 'validation_thermal_steps.csv'), index=False); print(df.round(3).to_string(index=False))
    rows = []
    for f in sorted(glob.glob(os.path.join(V, 'gate_thermal_*.mat'))):
        d = sio.loadmat(f); row = dict(case=int(os.path.basename(f)[13:15]))
        for k in d:
            if k.startswith('__'): continue
            v = scal(d, k)
            if isinstance(v, float): row[k] = v
            elif v is not None and v.ndim == 1 and v.size <= 6:
                for i, x in enumerate(v): row[f'{k}_{i + 1}'] = x
        rows.append(row)
    if rows:
        df = pd.DataFrame(rows); df.to_csv(os.path.join(T, 'validation_gate_thermal.csv'), index=False); print(df.round(3).to_string(index=False))
