"""Parse the serial log of the microcontroller benchmark (embedded/diag_bench) into tables.
Usage: python collect_embedded.py [log]   (default: results/embedded/esp32h2_log.txt)
Writes results/tables/embedded_timing.csv (one row per stage) and embedded_check.csv (one row per test window)."""
import json, os, re, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGES = ['vds_flag', 'features', 'scale', 'rules', 'trees', 'fmanet_fixed', 'fmanet_float']


def kv(line):
    return dict(re.findall(r'(\w+)=([^\s]+)', line))


def main(log=None):
    log = log or os.path.join(ROOT, 'results', 'embedded', 'esp32h2_log.txt')
    lines = [l.strip() for l in open(log, encoding='utf-8-sig') if l.strip()]
    last = max(i for i, l in enumerate(lines) if l.startswith('INFO'))          # last complete run in the log
    lines = lines[last:]
    assert 'DONE' in lines, 'incomplete log'
    info = kv(lines[0]); times, chk = [], {}
    for l in lines:
        if l.startswith('TIME'):
            d = kv(l); times.append(dict(test=int(d['test']), stage=d['stage'], reps=int(d['reps']), us_mean=float(d['us_mean']), us_min=float(d['us_min'])))
        elif l.startswith('CHK'):
            d = kv(l); c = chk.setdefault(int(d['test']), {})
            if 'float' in d:
                c.update(cls_float=int(d['float']), err_float=float(d['err']))
            else:
                e = re.findall(r'err=([^\s]+)', l); r = d['rule'].split('/')
                c.update(scenario=int(d['scen']), label=int(d['label']), feat_rel=float(d['feat_rel']), feat_scaled=float(d['feat_scaled']), vds_flag=int(d['vds_flag']),
                         cls_rule=int(r[0]), ref_rule=int(r[1]), cls_trees=int(d['xgb']), err_trees=float(e[0]), cls_fixed=int(d['fixed']), err_fixed=float(e[1]))
    t = pd.DataFrame(times); c = pd.DataFrame([dict(test=k, **v) for k, v in sorted(chk.items())])
    g = t.groupby('stage').agg(ms_mean=('us_mean', lambda v: v.mean() / 1e3), ms_min=('us_min', lambda v: v.min() / 1e3),
                               ms_max=('us_mean', lambda v: v.max() / 1e3), tests=('test', 'nunique')).reindex(STAGES).reset_index()
    g['cpu_mhz'] = int(info.get('cpu_mhz', 0))
    out = os.path.join(ROOT, 'results', 'tables'); os.makedirs(out, exist_ok=True)
    g.to_csv(os.path.join(out, 'embedded_timing.csv'), index=False); c.to_csv(os.path.join(out, 'embedded_check.csv'), index=False)
    return info, g, c


if __name__ == '__main__':
    pd.set_option('display.width', 220); pd.set_option('display.max_columns', 30)
    info, g, c = main(sys.argv[1] if len(sys.argv) > 1 else None)
    print(info); print(g.to_string(index=False)); print(c.to_string(index=False))
