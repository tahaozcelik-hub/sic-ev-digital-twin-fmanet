"""Run every analysis that feeds the paper (results/tables), then regenerate paper/numbers.tex and paper/tab_*.tex.
Steps whose inputs do not exist yet are reported and skipped. Usage: python make_all.py"""
import os, subprocess, sys, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as a, fm

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = [
    ('main summary', lambda: a.summary_table('main', 'blind')),
    ('set accuracy', lambda: a.set_accuracy('main', models=('fmanet', 'concat_matched', 'physics_only', 'xgb', 'rules'))),
    ('calibration', lambda: a.calibration('main')),
    ('confusion', lambda: a.confusion('main', models=('fmanet', 'xgb', 'rules'))),
    ('cooling breakdown', lambda: a.cooling_breakdown()),
    ('window', lambda: a.variants_table(['w06', 'w09', 'w12', 's2', 's5'], 'window')),
    ('sampling', lambda: a.variants_table(['adc50', 'adc100', 'aaf20', 'aaf0', 'aaf2o40', 'off03'], 'sampling')),
    ('datasize', lambda: a.datasize_table()),
    ('latency', lambda: a.latency('latency_lat_train2')),
    ('latency vds flag', lambda: a.latency_vds_flag()),
    ('severity', lambda: a.severity('main')),
    ('compound', lambda: a.compound('main')),
    ('prevalence', lambda: a.prevalence('main')),
    ('observability', lambda: a.observability('main')),
    ('robustness', lambda: a.robust_table()),
    ('few-shot summary', lambda: a.fewshot_table()),
]
if __name__ == '__main__':
    for name, f in STEPS:
        try:
            f(); print('ok     ', name, flush=True)
        except Exception as err:
            print('SKIPPED', name, '->', type(err).__name__, str(err)[:120], flush=True)
    for script in ('featgroups.py', 'negseq_check.py', 'collect_validation.py', 'cost_chain.py', 'collect_embedded.py', 'fig_data.py', 'build_figures.py', 'paper_tables.py', 'paper_numbers.py'):
        r = subprocess.run([sys.executable, '-I', os.path.join(HERE, script)], capture_output=True, text=True)
        print('ok     ' if r.returncode == 0 else 'FAILED ', script, (r.stdout.strip().splitlines() or [''])[-1][:100], r.stderr.strip()[-200:] if r.returncode else '', flush=True)
