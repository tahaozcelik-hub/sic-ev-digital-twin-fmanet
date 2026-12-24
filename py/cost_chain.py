"""Single-thread desktop execution time of every stage of the diagnosis chain for one window (tier S),
measured with the Python reference implementation. Usage: python cost_chain.py [--src archive_cj3] [--seed 0]
Writes results/tables/cost_chain.csv (stage, median and 95th percentile in ms)."""
import argparse, os, pickle, sys, time
import numpy as np, pandas as pd, scipy.io as sio, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_dataset as bd, fm

ROOT = fm.ROOT


def timed(fn, reps):
    t = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); t.append(1e3 * (time.perf_counter() - t0))
    return t


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--src', default=None); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n', type=int, default=40)
    a = ap.parse_args(); torch.set_num_threads(1); tier = 'S'
    raw = os.path.join(ROOT, a.src, 'raw') if a.src else os.path.join(ROOT, 'data', 'raw')
    dsd = os.path.join(ROOT, a.src, 'ds') if a.src else os.path.join(ROOT, 'data', 'ds')
    res = os.path.join(ROOT, a.src, 'results', 'main') if a.src else os.path.join(ROOT, 'results', 'main')

    def load_set(name):
        z = np.load(os.path.join(dsd, 'base', name + '.npz')); d = {k: z[k] for k in z.files}
        lab = fm.manifest().loc[d['ids'], 'label'].values
        d['y'] = np.array([fm.CLASSES.index(l) for l in lab]); return d

    dev = fm.make_inputs(load_set('dev'), tier); tr_m, _ = fm.split_dev(dev['y'], 0)
    norm = fm.Normalizer().fit({k: (v[tr_m] if isinstance(v, np.ndarray) else v) for k, v in dev.items()})
    blind = fm.make_inputs(load_set('blind'), tier); cfg = dict(bd.DEFAULT); man = bd.load_manifest()
    ck = torch.load(os.path.join(res, f'fmanet__{tier}__s{a.seed}.pt'), weights_only=False)
    net = fm.build_model('fmanet', dict(fast=blind['fast'].shape[1], slow=blind['slow'].shape[1], feat=blind['feat'].shape[1]))
    net.load_state_dict(ck['state']); net.eval()
    with open(os.path.join(res, f'xgb__{tier}__s{a.seed}.pkl'), 'rb') as fh: xgb = pickle.load(fh)
    with open(os.path.join(res, f'rules__{tier}__s{a.seed}.pkl'), 'rb') as fh: rc = pickle.load(fh)
    xgb.set_params(n_jobs=1)

    rng = np.random.default_rng(0); pick = rng.choice(len(blind['ids']), a.n, replace=False)
    T = {k: [] for k in ('features', 'scale', 'rules', 'trees', 'fmanet')}
    for i in pick:
        sid = int(blind['ids'][i]); row = next(r for r in man[man.id == sid].itertuples())
        rec = sio.loadmat(os.path.join(raw, 'blind', f's{sid:05d}.mat'), squeeze_me=True, struct_as_record=False)
        dr, r2 = bd.sensor_draws(cfg, sid); fw = bd.fast_window(rec, row, cfg, dr, r2); sl = bd.slow_window(rec, row, cfg, dr, r2)
        T['features'] += timed(lambda: bd.features(fw, sl, row, cfg, dr), 3)
        one = {k: v[i:i + 1] for k, v in blind.items() if isinstance(v, np.ndarray)}
        T['scale'] += timed(lambda: norm.apply(one), 5)
        x = norm.apply(one); xt = {k: torch.from_numpy(x[k]) for k in ('fast', 'slow', 'feat', 'op')}
        T['rules'] += timed(lambda: rc.predict_proba(x['feat']), 5)
        T['trees'] += timed(lambda: xgb.predict_proba(x['feat']), 5)
        with torch.no_grad():
            T['fmanet'] += timed(lambda: net(xt), 5)
    df = pd.DataFrame([dict(stage=k, ms_median=float(np.median(v)), ms_p95=float(np.quantile(v, 0.95)), n=len(v)) for k, v in T.items()])
    out = os.path.join(ROOT, 'results', 'tables'); os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, 'cost_chain.csv'), index=False)
    print(df.to_string(index=False))
