"""Experiment launcher: runs lists of (model, tier, seed) jobs in a process pool.
Usage: python exp.py --exp main --procs 8"""
import argparse, os, sys, json, itertools, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FUSION = ['fmanet', 'reference', 'concat_matched', 'concat_plain', 'early', 'gmu', 'film', 'mmtm', 'lmf', 'xattn',
          'electrical_only', 'thermal_only', 'physics_only']
CLASSICAL = ['logreg', 'svm', 'knn', 'rf', 'xgb', 'rules']
VAR_MODELS = ['fmanet', 'concat_matched', 'physics_only', 'xgb', 'rules']
ABLATION = ['fmanet_zero_cond', 'fmanet_no_inter', 'fmanet_random_proj', 'fmanet_plus_et', 'fmanet_only_et',
            'fmanet_ep_only', 'fmanet_tp_only', 'fmanet_no_mask', 'fmanet_no_physics']


def one(job):
    import run
    try:
        p = run.run(**job)
        return job, None
    except Exception as e:                       # keep the pool alive, report at the end
        import traceback
        return job, traceback.format_exc()


def jobs_for(exp, seeds):
    J = []
    if exp == 'main':
        for m, t, s in itertools.product(FUSION + CLASSICAL + ABLATION, ['M', 'E', 'S'], seeds):
            J.append(dict(model_name=m, tier=t, seed=s, tag='base', out_dir='main', save_model=True))
    elif exp == 'early':                         # learnability check on a partial dev set
        for m, t, s in itertools.product(['fmanet', 'concat_matched', 'electrical_only', 'thermal_only',
                                          'physics_only', 'xgb', 'logreg'], ['M', 'E', 'S'], seeds):
            J.append(dict(model_name=m, tier=t, seed=s, tag='early', out_dir='early'))
    elif exp == 'smoke':
        for m, s in itertools.product(['fmanet', 'xgb', 'reference'], seeds):
            J.append(dict(model_name=m, tier='S', seed=s, tag='test', out_dir='smoke', dev_set='pilot'))
    elif exp.startswith('variant:'):             # data-set variants: train and test on each
        for tag in exp.split(':', 1)[1].split(','):
            for m, t, s in itertools.product(VAR_MODELS, ['M', 'S'], seeds):
                J.append(dict(model_name=m, tier=t, seed=s, tag=tag, out_dir='variant_' + tag))
    elif exp.startswith('robust:'):              # trained on base, tested on perturbed sensor data
        tags = exp.split(':', 1)[1].split(',')
        for m, t, s in itertools.product(VAR_MODELS, ['M', 'S'], seeds):
            J.append(dict(model_name=m, tier=t, seed=s, tag='base', out_dir='robust', eval_tags=['base'] + tags))
    elif exp.startswith('robust_aug:'):          # trained on the sensor-degraded population, same tests
        tags = exp.split(':', 1)[1].split(',')
        for m, t, s in itertools.product(VAR_MODELS, ['M', 'S'], seeds):
            J.append(dict(model_name=m, tier=t, seed=s, tag='aug', out_dir='robust_aug', eval_tags=['base'] + tags))
    elif exp.startswith('latency:'):             # trained on randomly placed short windows, tested at fixed delays after onset
        train, tags = exp.split(':')[1], exp.split(':')[2].split(',')
        for m, t, s in itertools.product(VAR_MODELS + ['electrical_only'], ['M', 'S'], seeds):
            J.append(dict(model_name=m, tier=t, seed=s, tag=train, out_dir='latency' if train == 'lat_train' else 'latency_' + train, eval_tags=tags))
    elif exp == 'datasize':
        for m, t, s, f in itertools.product(['fmanet', 'concat_matched', 'physics_only', 'xgb'], ['M', 'S'], seeds, [0.125, 0.25, 0.5]):
            J.append(dict(model_name=m, tier=t, seed=s, tag='base', out_dir=f'datasize_{f}', train_frac=f))
    return J


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', required=True); ap.add_argument('--procs', type=int, default=6)
    ap.add_argument('--seeds', type=int, nargs='*', default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    J = jobs_for(a.exp, a.seeds); t0 = time.time(); bad = 0
    with Pool(a.procs) as pool:
        for k, (job, err) in enumerate(pool.imap_unordered(one, J)):
            if err:
                bad += 1; print('FAILED', job, err, flush=True)
            if (k + 1) % 20 == 0 or k + 1 == len(J):
                print(f'{k + 1}/{len(J)} done, {bad} failed, {time.time() - t0:.0f} s', flush=True)
