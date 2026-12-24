"""Export the example records and compile all figures of the paper (figures/fig_*.tex -> pdf).
Run after fig_data.py. Fig. 1 (fig_benchmark) is compiled only if its pdf is missing."""
import os, subprocess, sys
FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'figures')
subprocess.run([sys.executable, '-I', os.path.join(FIG, 'make_signatures.py')], check=True, capture_output=True, text=True)
bad = []
for name in ('fig_benchmark', 'fig_signatures', 'fig_chain', 'fig_blind', 'fig_severity', 'fig_stress'):
    if name == 'fig_benchmark' and os.path.exists(os.path.join(FIG, name + '.pdf')): continue
    r = subprocess.run(['pdflatex', '-interaction=nonstopmode', name + '.tex'], cwd=FIG, capture_output=True, text=True, errors='ignore')
    if r.returncode != 0 or '\n!' in r.stdout: bad.append(name)
print('figures compiled' if not bad else 'figure errors: ' + ', '.join(bad))
sys.exit(1 if bad else 0)
