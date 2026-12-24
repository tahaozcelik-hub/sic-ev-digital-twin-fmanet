"""Transfer protocols on the shifted sets (needs the models saved by the main experiment).
For every transfer set, tier, model and seed, the set is split into an adaptation part (k records per class)
and a test part (the rest); the same test part is scored under three protocols:
  zero   : model and scaling exactly as trained on the development set
  recal  : healthy-baseline recalibration - the healthy reference mean of the feature scaling is re-estimated
           from the k healthy adaptation records only (no fault data, no weight update)
  tune   : recal + weight update with all 4k labelled adaptation records (rehearsal with source data)
Usage: python fewshot.py --procs 5"""
import argparse, os, sys, json, itertools, copy, pickle, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SETS = ['transfer_fsw', 'transfer_deadtime', 'transfer_device', 'transfer_range', 'transfer_ctrl', 'transfer_machine']
MODELS = ['fmanet', 'concat_matched', 'physics_only', 'xgb']
KS = [2, 5, 10]


def one(job):
    import torch, torch.nn.functional as F, fm, run
    torch.set_num_threads(1)
    name, tier, seed, src = job; out = os.path.join(fm.ROOT, 'results', src); stem = f'{name}__{tier}__s{seed}'
    dev = fm.make_inputs(fm.load_set('base', 'dev'), tier); tr_m, _ = fm.split_dev(dev['y'], 0)
    sub = lambda d, m: {k: (v[m] if isinstance(v, np.ndarray) else v) for k, v in d.items()}
    raw_tr = sub(dev, tr_m); norm = fm.Normalizer().fit(raw_tr); tr = norm.apply(raw_tr)
    if name in run.CLASSICAL:
        with open(os.path.join(out, stem + '.pkl'), 'rb') as fh: clf = pickle.load(fh)
        prob = lambda mdl, x: mdl.predict_proba(x['feat'])
    else:
        dims = dict(fast=tr['fast'].shape[1], slow=tr['slow'].shape[1], feat=tr['feat'].shape[1])
        clf = fm.build_model(name, dims); clf.load_state_dict(torch.load(os.path.join(out, stem + '.pt'), weights_only=False)['state']); clf.eval()
        prob = lambda mdl, x: fm.softmax(fm.predict(mdl, x))
    rows = []
    for s in SETS:
        d = fm.load_set('base', s)
        if d is None: continue
        raw = fm.make_inputs(d, tier); y = raw['y']
        for k in KS:
            rng = np.random.default_rng(7919 * seed + 31 * k + SETS.index(s))
            ad = np.zeros(len(y), bool)
            for c in range(4):
                idx = np.where(y == c)[0]
                if len(idx) <= k + 4: continue
                ad[rng.permutation(idx)[:k]] = True
            te = ~ad; r_ad, r_te = sub(raw, ad), sub(raw, te)
            m0 = fm.metrics(prob(clf, norm.apply(r_te)), r_te['y'])
            n2 = copy.deepcopy(norm); h = r_ad['feat'][r_ad['y'] == 0]
            n2.m['feat'] = h.mean(0, keepdims=True)                       # healthy reference re-centred on the target unit
            x_te, x_ad = n2.apply(r_te), n2.apply(r_ad)
            m1 = fm.metrics(prob(clf, x_te), r_te['y'])
            if name in run.CLASSICAL:
                c2 = run.classical(name, seed)
                X = np.concatenate([tr['feat'], x_ad['feat']]); Y = np.concatenate([tr['y'], x_ad['y']])
                w = np.concatenate([np.ones(len(tr['y'])), np.full(len(x_ad['y']), max(1.0, 0.25 * len(tr['y']) / len(x_ad['y'])))])
                c2.fit(X, Y, sample_weight=w); m2 = fm.metrics(c2.predict_proba(x_te['feat']), r_te['y'])
            else:
                c2 = copy.deepcopy(clf); torch.manual_seed(seed); opt = torch.optim.Adam(c2.parameters(), lr=1e-4)
                ya, ys = torch.from_numpy(x_ad['y']).long(), torch.from_numpy(tr['y']).long(); c2.eval()   # frozen batch-norm statistics
                for it in range(120):
                    ia = rng.integers(0, len(ya), 16); isrc = rng.integers(0, len(ys), 16)
                    loss = F.cross_entropy(c2(fm.to_t(x_ad, ia)), ya[ia]) + F.cross_entropy(c2(fm.to_t(tr, isrc)), ys[isrc])
                    opt.zero_grad(); loss.backward(); opt.step()
                m2 = fm.metrics(prob(c2, x_te), r_te['y'])
            for proto, m in (('zero', m0), ('recal', m1), ('tune', m2)):
                rows.append(dict(set=s, model=name, tier=tier, seed=seed, k=k, proto=proto, n_test=int(te.sum()), acc=m['acc'], macro_f1=m['macro_f1'],
                                 rec_healthy=m['recall'][0], rec_gate=m['recall'][1], rec_rds=m['recall'][2], rec_cool=m['recall'][3]))
    return rows


if __name__ == '__main__':
    import pandas as pd, fm
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=5); ap.add_argument('--src', default='main')
    ap.add_argument('--seeds', type=int, nargs='*', default=[0, 1, 2, 3, 4]); ap.add_argument('--models', nargs='*', default=MODELS)
    a = ap.parse_args(); J = [(m, t, s, a.src) for m, t, s in itertools.product(a.models, ['M', 'S'], a.seeds)]; R = []
    with Pool(a.procs) as pool:
        for rows in pool.imap_unordered(one, J): R += rows
    df = pd.DataFrame(R); out = os.path.join(fm.ROOT, 'results', 'tables'); os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, 'fewshot.runs.csv'), index=False)
    g = df.groupby(['set', 'tier', 'model', 'k', 'proto'])[['acc', 'macro_f1', 'rec_healthy', 'rec_rds', 'rec_cool']].agg(['mean', 'std']).round(3)
    g.to_csv(os.path.join(out, 'fewshot.csv')); print(g.xs('acc', axis=1, level=0).unstack('proto').to_string())
