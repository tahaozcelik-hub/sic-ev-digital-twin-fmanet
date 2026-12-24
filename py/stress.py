"""Input-dependence test of the trained fusion networks (needs the models saved by the main experiment):
one network input is replaced by zeros (the training mean after scaling) at test time.
Usage: python stress.py [--src main]  -> results/tables/stress_missing.csv"""
import argparse, os, sys, itertools, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, fm

MODELS = ['fmanet', 'fmanet_no_mask', 'concat_matched', 'reference', 'gmu', 'xattn']
CASES = {'none': (), 'no_fast': ('fast',), 'no_slow': ('slow',), 'no_feat': ('feat',), 'feat_only': ('fast', 'slow'),
         'fast_only': ('slow', 'feat'), 'slow_only': ('fast', 'feat')}

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--src', default='main'); ap.add_argument('--key', default='blind')
    a = ap.parse_args(); torch.set_num_threads(4); rows = []
    for tier in 'MES':
        dev = fm.make_inputs(fm.load_set('base', 'dev'), tier); tr_m, _ = fm.split_dev(dev['y'], 0)
        norm = fm.Normalizer().fit({k: (v[tr_m] if isinstance(v, np.ndarray) else v) for k, v in dev.items()})
        x = norm.apply(fm.make_inputs(fm.load_set('base', a.key), tier)); y = x['y']
        dims = dict(fast=x['fast'].shape[1], slow=x['slow'].shape[1], feat=x['feat'].shape[1])
        for name, seed in itertools.product(MODELS, range(5)):
            p = os.path.join(fm.ROOT, 'results', a.src, f'{name}__{tier}__s{seed}.pt')
            if not os.path.isfile(p): continue
            model = fm.build_model(name, dims); model.load_state_dict(torch.load(p, weights_only=False)['state']); model.eval()
            for case, zero in CASES.items():
                xx = dict(x)
                for k in zero: xx[k] = np.zeros_like(x[k])
                m = fm.metrics(fm.softmax(fm.predict(model, xx)), y)
                rows.append(dict(tier=tier, model=name, seed=seed, case=case, acc=m['acc'], macro_f1=m['macro_f1'],
                                 rec_healthy=m['recall'][0], rec_gate=m['recall'][1], rec_rds=m['recall'][2], rec_cool=m['recall'][3]))
    df = pd.DataFrame(rows); out = os.path.join(fm.ROOT, 'results', 'tables'); os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, 'stress_missing.runs.csv'), index=False)
    g = df.groupby(['tier', 'model', 'case'])[['acc', 'rec_gate', 'rec_rds', 'rec_cool']].mean().round(3)
    g.to_csv(os.path.join(out, 'stress_missing.csv')); print(g['acc'].unstack('case').to_string())
