"""Train one model (or a classical baseline) and store its predictions on
every evaluation set. Usage: python run.py --model fmanet --tier M --seed 0"""
import argparse, os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import fm

EVAL_SETS = ['blind', 'healthy_extra', 'severity', 'transfer_fsw', 'transfer_deadtime', 'transfer_device',
             'transfer_range', 'transfer_ctrl', 'transfer_machine', 'compound']
CLASSICAL = ['logreg', 'svm', 'knn', 'rf', 'xgb', 'rules']


def classical(name, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    return dict(logreg=lambda: LogisticRegression(C=1.0, max_iter=2000),
                svm=lambda: SVC(C=10.0, gamma='scale', probability=True, random_state=seed),
                knn=lambda: KNeighborsClassifier(n_neighbors=7),
                rf=lambda: RandomForestClassifier(n_estimators=400, min_samples_leaf=2, random_state=seed, n_jobs=1),
                xgb=lambda: XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
                                          colsample_bytree=0.8, random_state=seed, n_jobs=1, verbosity=0))[name]()


class RuleChain:
    """Residual-threshold diagnosis chain (no learning beyond thresholds). Each fault
    mechanism has physically motivated residuals; a residual is scored by its deviation
    from the healthy training population and the alarm threshold of each rule is the
    q-quantile of the healthy training scores (fixed false-alarm design). Rules are
    evaluated in the order open switch -> on-state resistance -> cooling path."""
    SW = ['Au', 'Al', 'Bu', 'Bl', 'Cu', 'Cl']
    RES = dict(gate=(['i_vec_ripple', 'i_crest', 'i_zero_frac_a', 'i_zero_frac_b', 'i_zero_frac_c']
                     + [f'desat_frac_{t}' for t in SW] + [f'vds_rev_frac_{t}' for t in SW],
                     ['i_avg_norm_a', 'i_avg_norm_b', 'i_avg_norm_c']),
               rds=(['ron_rel_Au', 'ron_rel_Al', 'ron_rel_Bu', 'ron_rel_Bl', 'ron_rel_Cu', 'ron_rel_Cl'], []),
               cool=(['obs_ratio_A', 'obs_ratio_B', 'obs_ratio_C', 'obs_res_A_K', 'obs_res_B_K', 'obs_res_C_K',
                      'obs_cout_ratio', 'obs_cout_res_K', 'obs_gain_mean'], []))
    ORDER = [('gate', 1), ('rds', 2), ('cool', 3)]

    def __init__(self, names, q=0.99):
        self.names, self.q = list(names), q

    def _score(self, F, key):
        one, two = self.RES[key]
        cols = [(self.names.index(n), False) for n in one if n in self.names] + [(self.names.index(n), True) for n in two if n in self.names]
        if not cols:
            return np.full(len(F), -np.inf)
        z = [(np.abs(F[:, j] - self.mu[j]) if both else F[:, j] - self.mu[j]) / self.sd[j] for j, both in cols]
        return np.max(z, 0)

    def fit(self, F, y):
        h = F[y == 0]; self.mu = h.mean(0); self.sd = h.std(0) + 1e-9
        self.th = {k: (np.quantile(self._score(h, k), self.q) if np.isfinite(self._score(h, k)).all() else np.inf) for k in self.RES}
        return self

    def predict_proba(self, F):
        pred = np.zeros(len(F), int); done = np.zeros(len(F), bool)
        for key, cls in self.ORDER:
            hit = (self._score(F, key) > self.th[key]) & ~done
            pred[hit] = cls; done |= hit
        P = np.full((len(F), 4), 0.02); P[np.arange(len(F)), pred] = 0.94
        return P


def run(model_name, tier, seed, tag='base', train_tag=None, out_dir='runs', dev_set='dev', split_seed=0,
        train_frac=1.0, save_model=False, eval_tags=None):
    torch.set_num_threads(1)
    out = os.path.join(fm.ROOT, 'results', out_dir); os.makedirs(out, exist_ok=True)
    stem = f'{model_name}__{tier}__s{seed}'
    path = os.path.join(out, stem + '.npz')
    if os.path.isfile(path):
        return path
    t0 = time.time()
    dev = fm.make_inputs(fm.load_set(train_tag or tag, dev_set), tier)
    tr_m, va_m = fm.split_dev(dev['y'], split_seed)
    if train_frac < 1.0:
        rng = np.random.default_rng(1000 + seed); idx = np.where(tr_m)[0]
        keep = np.concatenate([rng.permutation(idx[dev['y'][idx] == c])[:max(2, int(round(train_frac * (dev['y'][idx] == c).sum())))] for c in range(4)])
        tr_m = np.zeros_like(tr_m); tr_m[keep] = True
    sub = lambda d, m: {k: (v[m] if isinstance(v, np.ndarray) else v) for k, v in d.items()}
    norm = fm.Normalizer().fit(sub(dev, tr_m))
    tr, va = norm.apply(sub(dev, tr_m)), norm.apply(sub(dev, va_m))
    evals = {'val': va}
    for et in (eval_tags or [tag]):
        for s in EVAL_SETS:
            d = fm.load_set(et, s)
            if d is not None:
                evals[s if et == tag and not eval_tags else f'{et}:{s}'] = norm.apply(fm.make_inputs(d, tier))
    res = dict(model=model_name, tier=tier, seed=seed, tag=tag, train_tag=train_tag or tag, n_train=int(tr_m.sum()))
    arrays = {}
    if model_name in CLASSICAL:
        clf = (RuleChain(tr['feat_names']) if model_name == 'rules' else classical(model_name, seed)).fit(tr['feat'], tr['y'])
        for k, e in evals.items():
            arrays[f'p_{k}'] = clf.predict_proba(e['feat']).astype(np.float32)
        res['params'] = 0
        if save_model:
            import pickle
            with open(os.path.join(out, stem + '.pkl'), 'wb') as fh: pickle.dump(clf, fh)
    else:
        model, info = fm.train_model(model_name, tr, va, seed)
        res.update(info)
        for k, e in evals.items():
            z = fm.predict(model, e); arrays[f'z_{k}'] = z.astype(np.float32); arrays[f'p_{k}'] = fm.softmax(z).astype(np.float32)
        if save_model:
            torch.save(dict(state=model.state_dict(), norm_m=norm.m, norm_s=norm.s), os.path.join(out, stem + '.pt'))
    for k, e in evals.items():
        arrays[f'y_{k}'] = e['y']; arrays[f'id_{k}'] = e['ids']
    res['val'] = fm.metrics(arrays['p_val'], va['y'])
    if 'blind' in evals: res['blind'] = fm.metrics(arrays['p_blind'], evals['blind']['y'])
    res['time_s'] = time.time() - t0
    np.savez_compressed(path, meta=json.dumps(res), **arrays)
    return path


def extend(out_dir, tier_filter=None):
    """Add predictions for evaluation sets that did not exist when a run was trained (needs saved models)."""
    out = os.path.join(fm.ROOT, 'results', out_dir); n_new = 0; cache = {}
    for f in sorted(os.listdir(out)):
        if not f.endswith('.npz'): continue
        path = os.path.join(out, f); z = dict(np.load(path)); res = json.loads(str(z['meta']))
        tier, tag, name = res['tier'], res['tag'], res['model']
        missing = [s for s in EVAL_SETS if f'p_{s}' not in z and fm.load_set(tag, s) is not None]
        if not missing: continue
        key = (tag, tier)
        if key not in cache:
            dev = fm.make_inputs(fm.load_set(res['train_tag'], 'dev'), tier); tr_m, _ = fm.split_dev(dev['y'], 0)
            sub = {k: (v[tr_m] if isinstance(v, np.ndarray) else v) for k, v in dev.items()}
            norm = fm.Normalizer().fit(sub)
            cache[key] = (norm, {s: norm.apply(fm.make_inputs(fm.load_set(tag, s), tier)) for s in EVAL_SETS if fm.load_set(tag, s) is not None})
        norm, ev = cache[key]; stem = f[:-4]
        if name in CLASSICAL:
            import pickle
            with open(os.path.join(out, stem + '.pkl'), 'rb') as fh: clf = pickle.load(fh)
        else:
            any_e = next(iter(ev.values()))
            dims = dict(fast=any_e['fast'].shape[1], slow=any_e['slow'].shape[1], feat=any_e['feat'].shape[1])
            model = fm.build_model(name, dims); ck = torch.load(os.path.join(out, stem + '.pt'), weights_only=False)
            model.load_state_dict(ck['state']); model.eval()
        for s in missing:
            e = ev[s]
            if name in CLASSICAL:
                z[f'p_{s}'] = clf.predict_proba(e['feat']).astype(np.float32)
            else:
                zz = fm.predict(model, e); z[f'z_{s}'] = zz.astype(np.float32); z[f'p_{s}'] = fm.softmax(zz).astype(np.float32)
            z[f'y_{s}'] = e['y']; z[f'id_{s}'] = e['ids']
        np.savez_compressed(path, **z); n_new += 1
    return n_new


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='fmanet'); ap.add_argument('--tier', default='M'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='base'); ap.add_argument('--out', default='runs'); ap.add_argument('--dev', default='dev')
    a = ap.parse_args()
    p = run(a.model, a.tier, a.seed, a.tag, out_dir=a.out, dev_set=a.dev)
    m = json.loads(str(np.load(p)['meta']))
    print(a.model, a.tier, a.seed, 'val acc %.3f' % m['val']['acc'], 'epochs', m.get('epochs'), 'params', m.get('params'), 'time %.0f s' % m['time_s'])
