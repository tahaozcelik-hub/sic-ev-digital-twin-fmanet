"""Feature-group control: where does the diagnostic information of the feature vector reside?
Gradient-boosted trees are retrained on the development set with one group of features removed
and evaluated on the blind set (five seeds, tiers M and S). Groups are defined by what a feature
needs: 'observer' = residuals of the nominal thermal observer; 'model' = every thermal feature
that uses the loss model or the observer (loss estimate, rise per estimated loss, gradients per
loss, observer group); 'ron' = on-resistance ratios from the on-state voltage; 'vdsflag' =
desaturation and body-diode fractions; 'current' = current-symmetry and voltage-reference features.
Writes results/tables/featgroups.csv. Usage: python featgroups.py"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fm, run

SEEDS = (0, 1, 2, 3, 4)
IS = dict(
    observer=lambda n: n.startswith('obs_'),
    model=lambda n: n.startswith(('obs_', 'rth_est_', 'ntc_grad_')) or n == 'loss_est_W',
    ron=lambda n: n.startswith(('ron_ratio_', 'ron_rel_')),
    ron_rel=lambda n: n.startswith('ron_rel_'),
    vdsflag=lambda n: n.startswith(('desat_frac_', 'vds_rev_frac_')),
    current=lambda n: n.startswith(('i_rms_ratio', 'i_dc_ratio', 'i_avg_norm', 'i_zero', 'i_vec_ripple', 'i_crest',
                                    'v_rms_ratio', 'v_dc_ratio', 'v_vec_ripple', 'power_ripple')),
)
VARIANTS = dict(full=(), no_observer=('observer',), no_model=('model',), no_current=('current',),
                no_ron=('ron',), no_ron_rel=('ron_rel',), no_vdsflag=('vdsflag',), no_current_vdsflag=('current', 'vdsflag'))


def main():
    rows = []
    for tier in 'MS':
        dev = fm.make_inputs(fm.load_set('base', 'dev'), tier)
        blind = fm.make_inputs(fm.load_set('base', 'blind'), tier)
        tr_m, _ = fm.split_dev(dev['y'], 0)
        sub = lambda d, m: {k: (v[m] if isinstance(v, np.ndarray) else v) for k, v in d.items()}
        norm = fm.Normalizer().fit(sub(dev, tr_m))
        tr, te = norm.apply(sub(dev, tr_m)), norm.apply(blind)
        names = [str(n) for n in tr['feat_names']]
        for var, drop in VARIANTS.items():
            keep = np.array([not any(IS[g](n) for g in drop) for n in names])
            if drop and keep.all():
                continue                                    # group not present in this tier
            for seed in SEEDS:
                clf = run.classical('xgb', seed).fit(tr['feat'][:, keep], tr['y'])
                pred = clf.predict_proba(te['feat'][:, keep]).argmax(1)
                r = dict(tier=tier, variant=var, seed=seed, n_feat=int(keep.sum()), acc=float((pred == te['y']).mean()))
                for c, lab in enumerate(fm.CLASSES):
                    r['rec_' + lab] = float((pred[te['y'] == c] == c).mean())
                rows.append(r)
    runs = pd.DataFrame(rows)
    g = runs.groupby(['tier', 'variant'], sort=False)
    out = g.mean(numeric_only=True).drop(columns='seed').join(g.acc.std().rename('acc_std')).reset_index()
    path = os.path.join(fm.ROOT, 'results', 'tables', 'featgroups.csv')
    out.to_csv(path, index=False)
    print(out.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
