"""Data-set variants of the sensor layer (tags and overrides) and a parallel builder.
Usage: python variants.py window|latency|sampling|robust|thermal|augment|all [--procs 6]"""
import argparse, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = ['dev', 'blind']                       # variants that are trained and tested on themselves
TEST = ['blind', 'healthy_extra']              # perturbed test data for models trained on base
VARIANTS = {
    'window': {   # E9: length of the fast window and of the thermal history
        'w06': (TRAIN, dict(win_len=0.006)), 'w09': (TRAIN, dict(win_len=0.009)), 'w12': (TRAIN, dict(win_len=0.012)),
        's2': (TRAIN, dict(n_slow=40)), 's5': (TRAIN, dict(n_slow=100))},
    'latency': {  # E10: 3-ms window placed at a fixed delay after the gate-fault onset
        'lat_train': (['dev'], dict(win_len=0.003, win_mode='random')),
        'lat_train2': (['dev'], dict(win_len=0.003, win_mode='randlog')),
        **{f'lat_{d}': (['blind'], dict(win_len=0.003, win_mode='onset', onset_delta=float(d) * 1e-3))
           for d in ('0.25', '0.5', '1', '2', '3', '5', '8')}},
    'sampling': {  # E11: sampling scheme and anti-aliasing filter
        'adc50': (TRAIN, dict(scheme='async_50000')), 'adc100': (TRAIN, dict(scheme='async_100000')),
        'aaf20': (TRAIN, dict(aaf_fc=20e3)), 'aaf0': (TRAIN, dict(aaf_fc=0)), 'aaf2o40': (TRAIN, dict(aaf_fc=40e3, aaf_order=2)),
        'off03': (TRAIN, dict(offset_scale=0.3))},
    'robust': {   # E13: models trained on base, tested with degraded sensors
        'n2': (TEST, dict(noise_scale=2)), 'n4': (TEST, dict(noise_scale=4)), 'o2': (TEST, dict(offset_scale=2)),
        'o3': (TEST, dict(offset_scale=3)), 'emi5': (TEST, dict(emi_amp=5)), 'emi15': (TEST, dict(emi_amp=15))},
    'thermal': {  # R3-4: relative error of the slow (reduced-order) temperature trajectories, test only
        **{f'tm_{n}': (TEST, dict(therm_scale=v)) for n, v in (('m10', 0.90), ('m5', 0.95), ('m2', 0.98), ('p2', 1.02), ('p5', 1.05), ('p10', 1.10))}},
    'augment': {  # E13: training population with randomly degraded sensors (noise x1-4, offsets x1-3, EMI 0-15 A)
        'aug': (['dev'], dict(rand_degrade=1))},
}

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('group'); ap.add_argument('--procs', type=int, default=6)
    a = ap.parse_args()
    groups = list(VARIANTS) if a.group == 'all' else [a.group]
    cmds = []
    for g in groups:
        for tag, (sets, over) in VARIANTS[g].items():
            c = [sys.executable, '-I', os.path.join(HERE, 'build_dataset.py'), '--tag', tag, '--sets', *sets]
            for k, v in over.items(): c += ['--set', f'{k}={v}']
            cmds.append((tag, c))
    running = []
    while cmds or running:
        while cmds and len(running) < a.procs:
            tag, c = cmds.pop(0); running.append((tag, subprocess.Popen(c, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)))
        tag, p = running.pop(0); out = p.communicate()[0]
        print(tag, 'ok' if p.returncode == 0 else 'FAILED', ' '.join(out.split()[-8:]), flush=True)
