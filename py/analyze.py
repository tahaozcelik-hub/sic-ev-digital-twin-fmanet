"""Aggregation of experiment runs into tables (results/tables/*.csv, *.md)."""
import os, sys, json, glob, itertools
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fm

RES = os.path.join(fm.ROOT, 'results')
TAB = os.path.join(RES, 'tables')


def load_runs(out_dir):
    runs = {}
    for p in sorted(glob.glob(os.path.join(RES, out_dir, '*.npz'))):
        z = np.load(p, allow_pickle=False); meta = json.loads(str(z['meta']))
        runs[(meta['model'], meta['tier'], meta['seed'])] = (meta, z)
    return runs


def probs(runs, model, tier, key, seeds=None):
    """Stack of probabilities (seed, n, class), labels and ids of one set."""
    P, y, ids = [], None, None
    for (m, t, s), (meta, z) in runs.items():
        if m == model and t == tier and (seeds is None or s in seeds) and f'p_{key}' in z.files:
            P.append(z[f'p_{key}']); y = z[f'y_{key}']; ids = z[f'id_{key}']
    return (np.stack(P) if P else None), y, ids


def late_fusion(runs, tier, key):
    parts = [probs(runs, m, tier, key) for m in ('electrical_only', 'thermal_only', 'physics_only')]
    if any(p[0] is None for p in parts): return None, None, None
    n = min(p[0].shape[0] for p in parts)
    return np.mean([p[0][:n] for p in parts], 0), parts[0][1], parts[0][2]


def boot_ci(correct, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed); n = correct.shape[-1]
    idx = rng.integers(0, n, (n_boot, n))
    v = correct.reshape(-1, n).mean(0)[idx].mean(1)
    return np.quantile(v, [0.025, 0.975])


def paired_boot(c_a, c_b, n_boot=5000, seed=0):
    """Paired bootstrap over test samples of the seed-averaged accuracy difference a-b."""
    rng = np.random.default_rng(seed); d = c_a.mean(0) - c_b.mean(0); n = len(d)
    v = d[rng.integers(0, n, (n_boot, n))].mean(1)
    p = 2 * min((v <= 0).mean(), (v >= 0).mean())
    return d.mean(), np.quantile(v, [0.025, 0.975]), min(1.0, p)


def mcnemar(a_ok, b_ok):
    b = int((a_ok & ~b_ok).sum()); c = int((~a_ok & b_ok).sum())
    return b, c, (1.0 if b + c == 0 else float(stats.binomtest(min(b, c), b + c, 0.5).pvalue))


def summary_table(out_dir='main', key='blind', ref='fmanet'):
    runs = load_runs(out_dir); rows = []
    models = sorted({m for m, _, _ in runs}); tiers = [t for t in 'MES' if any(k[1] == t for k in runs)]
    for tier in tiers:
        Pr, y, _ = probs(runs, ref, tier, key)
        for model in models + ['late_fusion']:
            P, yy, _ = late_fusion(runs, tier, key) if model == 'late_fusion' else probs(runs, model, tier, key)
            if P is None: continue
            mets = [fm.metrics(p, yy) for p in P]; ens = fm.metrics(P.mean(0), yy)
            corr = P.argmax(2) == yy
            ci = boot_ci(corr)
            row = dict(tier=tier, model=model, seeds=len(P),
                       acc_mean=np.mean([m['acc'] for m in mets]), acc_std=np.std([m['acc'] for m in mets], ddof=1) if len(P) > 1 else 0,
                       acc_ci_lo=ci[0], acc_ci_hi=ci[1], f1_mean=np.mean([m['macro_f1'] for m in mets]),
                       nll=np.mean([m['nll'] for m in mets]), ece=np.mean([m['ece'] for m in mets]),
                       ens_acc=ens['acc'], ens_f1=ens['macro_f1'])
            for k, c in enumerate(fm.CLASSES):
                row[f'rec_{c}'] = np.mean([m['recall'][k] for m in mets]); row[f'prec_{c}'] = np.mean([m['precision'][k] for m in mets])
            ng = yy != 1                                    # without the gate-open class (scenarios and decisions)
            a3 = (P[:, ng].argmax(2) == yy[ng]).mean(1)
            row.update(acc3_mean=a3.mean(), acc3_std=a3.std(ddof=1) if len(P) > 1 else 0, f1_std=np.std([m['macro_f1'] for m in mets], ddof=1) if len(P) > 1 else 0)
            if Pr is not None and model != ref:
                n = min(len(P), len(Pr)); cr = Pr.argmax(2) == y
                d, dci, p = paired_boot(cr[:n], corr[:n])
                b, c, pm = mcnemar(Pr.mean(0).argmax(1) == y, P.mean(0).argmax(1) == yy)
                row.update(ref_minus=d, ref_minus_lo=dci[0], ref_minus_hi=dci[1], p_boot=p, mcnemar_p=pm)
                if n > 1:
                    row['p_seed_t'] = float(stats.ttest_rel(cr[:n].mean(1), corr[:n].mean(1)).pvalue)
            rows.append(row)
    df = pd.DataFrame(rows)
    os.makedirs(TAB, exist_ok=True)
    df.to_csv(os.path.join(TAB, f'{out_dir}_{key.replace(":", "_")}.csv'), index=False)
    return df


def set_accuracy(out_dir='main', models=('fmanet', 'concat_matched', 'xgb'), keys=None):
    runs = load_runs(out_dir); rows = []
    keys = keys or sorted({f[2:] for _, z in runs.values() for f in z.files if f.startswith('p_')})
    for tier, model, key in itertools.product('MES', models, keys):
        P, y, ids = probs(runs, model, tier, key)
        if P is None: continue
        ok = y >= 0
        if not ok.any(): continue
        acc = (P.argmax(2)[:, ok] == y[ok]).mean(1)
        row = dict(tier=tier, model=model, set=key, n=int(ok.sum()), acc_mean=acc.mean(), acc_std=acc.std(ddof=1) if len(acc) > 1 else 0)
        for k, c in enumerate(fm.CLASSES):
            m = y == k
            row[f'rec_{c}'] = (P.argmax(2)[:, m] == k).mean() if m.any() else np.nan
        rows.append(row)
    df = pd.DataFrame(rows); os.makedirs(TAB, exist_ok=True)
    df.to_csv(os.path.join(TAB, f'{out_dir}_sets.csv'), index=False)
    return df


def logits_of(z, key):
    return z[f'z_{key}'] if f'z_{key}' in z.files else np.log(np.clip(z[f'p_{key}'], 1e-6, 1))


def fit_temperature(zv, yv):
    """Single temperature minimising the validation NLL (golden-section search on log T)."""
    from scipy.optimize import minimize_scalar
    def nll(lt):
        p = fm.softmax(zv / np.exp(lt)); return -np.log(np.clip(p[np.arange(len(yv)), yv], 1e-12, 1)).mean()
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method='bounded').x))


def classwise_ece(p, y, bins=10):
    """Mean over classes of the one-vs-rest calibration error of the class probability."""
    out = []
    for c in range(p.shape[1]):
        conf, hit = p[:, c], (y == c).astype(float); e = 0.0
        edges = np.linspace(0, 1, bins + 1); edges[0] = -1e-9
        for b in range(bins):
            m = (conf > edges[b]) & (conf <= edges[b + 1])
            if m.any(): e += m.mean() * abs(hit[m].mean() - conf[m].mean())
        out.append(e)
    return float(np.mean(out)), out


def calibration(out_dir='main', models=('fmanet', 'concat_matched', 'reference', 'xgb'), key='blind'):
    runs = load_runs(out_dir); rows = []; curves = {}
    for (m, t, s), (meta, z) in runs.items():
        if m not in models or f'p_{key}' not in z.files: continue
        zv, yv, zt, yt = logits_of(z, 'val'), z['y_val'], logits_of(z, key), z[f'y_{key}']
        T = fit_temperature(zv, yv)
        for name, pt in (('raw', fm.softmax(zt)), ('temp', fm.softmax(zt / T))):
            mt = fm.metrics(pt, yt); cw, per = classwise_ece(pt, yt)
            rows.append(dict(tier=t, model=m, seed=s, cal=name, T=T, acc=mt['acc'], nll=mt['nll'], brier=mt['brier'], ece=mt['ece'],
                             ece_mass=mt['ece_mass'], cw_ece=cw, **{f'cw_{c}': v for c, v in zip(fm.CLASSES, per)}))
            curves.setdefault((t, m, name), []).append((pt.max(1), pt.argmax(1) == yt))
    df = pd.DataFrame(rows); os.makedirs(TAB, exist_ok=True)
    df.to_csv(os.path.join(TAB, f'{out_dir}_calibration_runs.csv'), index=False)
    g = df.groupby(['tier', 'model', 'cal']).mean(numeric_only=True).drop(columns='seed').reset_index()
    g.to_csv(os.path.join(TAB, f'{out_dir}_calibration.csv'), index=False)
    rel = []
    for (t, m, name), lst in curves.items():           # pooled reliability diagram data
        conf = np.concatenate([c for c, _ in lst]); ok = np.concatenate([o for _, o in lst])
        for b in range(10):
            k = (conf > b / 10) & (conf <= (b + 1) / 10)
            rel.append(dict(tier=t, model=m, cal=name, bin=b, n=int(k.sum()), conf=conf[k].mean() if k.any() else np.nan, acc=ok[k].mean() if k.any() else np.nan))
    pd.DataFrame(rel).to_csv(os.path.join(TAB, f'{out_dir}_reliability.csv'), index=False)
    return g


def wilson(k, n, zc=1.96):
    if n == 0: return np.nan, np.nan
    p = k / n; d = 1 + zc ** 2 / n; c = p + zc ** 2 / (2 * n); h = zc * np.sqrt(p * (1 - p) / n + zc ** 2 / (4 * n ** 2))
    return (c - h) / d, (c + h) / d


def prevalence(out_dir='main', models=('fmanet', 'concat_matched', 'xgb', 'rules'), priors=(1e-1, 1e-2, 1e-3, 1e-4), taus=(0.0, 0.9, 0.99)):
    """False-alarm rate on all held-out healthy scenarios (blind + healthy_extra), detection
    rate on the blind fault scenarios and the positive predictive value at a given fault
    prevalence. An alarm is raised when the predicted class is a fault and its probability
    is at least tau (tau = 0: plain arg-max decision). Predictions of all seeds are pooled."""
    runs = load_runs(out_dir); rows = []
    for tier, model in itertools.product('MES', models):
        Pb, yb, _ = probs(runs, model, tier, 'blind'); Ph, yh, _ = probs(runs, model, tier, 'healthy_extra')
        if Pb is None: continue
        H = Pb[:, yb == 0] if Ph is None else np.concatenate([Pb[:, yb == 0], Ph], 1)
        Fp, yf = Pb[:, yb > 0], yb[yb > 0]
        for tau in taus:
            alarm_h = (H.argmax(2) > 0) & (H.max(2) >= tau); alarm_f = (Fp.argmax(2) > 0) & (Fp.max(2) >= tau)
            far = alarm_h.mean(); tpr = alarm_f.mean(); lo, hi = wilson(alarm_h.mean(0).sum(), H.shape[1])
            row = dict(tier=tier, model=model, tau=tau, n_healthy=H.shape[1], far=far, far_lo=lo, far_hi=hi, tpr=tpr,
                       correct_id=((Fp.argmax(2) == yf) & alarm_f).mean())
            for k, c in enumerate(fm.CLASSES[1:], 1):
                row[f'tpr_{c}'] = alarm_f[:, yf == k].mean()
            for pi in priors:
                row[f'ppv_{pi:g}'] = pi * tpr / max(pi * tpr + (1 - pi) * far, 1e-12)
                row[f'ppv_lo_{pi:g}'] = pi * tpr / max(pi * tpr + (1 - pi) * hi, 1e-12)   # with the upper bound of the false-alarm rate
            rows.append(row)
    df = pd.DataFrame(rows); os.makedirs(TAB, exist_ok=True); df.to_csv(os.path.join(TAB, f'{out_dir}_prevalence.csv'), index=False)
    return df


def severity(out_dir='main', models=('fmanet', 'concat_matched', 'xgb', 'rules')):
    """Detection (any fault alarm) and correct identification versus fault severity."""
    runs = load_runs(out_dir); man = fm.manifest(); rows = []
    for tier, model in itertools.product('MES', models):
        P, y, ids = probs(runs, model, tier, 'severity')
        if P is None: continue
        sev = man.loc[ids, 'severity'].values; pred = P.argmax(2)
        for c in np.unique(y):
            for v in np.unique(sev[y == c]):
                k = (y == c) & (sev == v)
                rows.append(dict(tier=tier, model=model, label=fm.CLASSES[c], severity=v, n=int(k.sum()),
                                 detect=(pred[:, k] > 0).mean(), identify=(pred[:, k] == c).mean()))
    df = pd.DataFrame(rows); os.makedirs(TAB, exist_ok=True); df.to_csv(os.path.join(TAB, f'{out_dir}_severity.csv'), index=False)
    return df


def compound(out_dir='main', models=('fmanet', 'concat_matched', 'xgb', 'rules')):
    """Share of each predicted class on the compound-fault scenarios (not seen in training)."""
    runs = load_runs(out_dir); man = fm.manifest(); rows = []
    for tier, model in itertools.product('MES', models):
        P, y, ids = probs(runs, model, tier, 'compound')
        if P is None: continue
        lab = man.loc[ids, 'label'].values; pred = P.argmax(2)
        for l in np.unique(lab):
            k = lab == l
            rows.append(dict(tier=tier, model=model, label=l, n=int(k.sum()), **{f'pred_{c}': (pred[:, k] == j).mean() for j, c in enumerate(fm.CLASSES)}))
    df = pd.DataFrame(rows); os.makedirs(TAB, exist_ok=True); df.to_csv(os.path.join(TAB, f'{out_dir}_compound.csv'), index=False)
    return df


def confusion(out_dir='main', models=('fmanet',), key='blind'):
    """Seed-summed confusion matrices."""
    runs = load_runs(out_dir); out = {}
    for tier, model in itertools.product('MES', models):
        P, y, _ = probs(runs, model, tier, key)
        if P is None: continue
        cm = np.zeros((4, 4), int)
        for p in P:
            for t, q in zip(y, p.argmax(1)): cm[t, q] += 1
        out[(tier, model)] = cm
        pd.DataFrame(cm, index=fm.CLASSES, columns=fm.CLASSES).to_csv(os.path.join(TAB, f'{out_dir}_cm_{model}_{tier}_{key}.csv'))
    return out


def latency(out_dir='latency'):
    """Gate-open detection versus the delay between fault onset and the end of the (short) window.
    detect = gate-open predicted on gate-open scenarios; false = gate-open predicted on all other scenarios."""
    runs = load_runs(out_dir); man = fm.manifest(); rows = []
    keys = sorted({f[2:] for _, z in runs.values() for f in z.files if f.startswith('p_') and ':' in f})
    for (model, tier), key in itertools.product(sorted({(m, t) for m, t, _ in runs}), keys):
        P, y, ids = probs(runs, model, tier, key)
        if P is None: continue
        pred = P.argmax(2); g = y == 1; inter = man.loc[ids, 'fault_duty'].values < 1
        det = (pred[:, g] == 1).mean(1); delay = float(key.split(':')[0].split('_')[1])
        fe = os.path.join(TAB, 'gate_first_effect.csv')      # physical bound of current-based detection (gate_bound.py)
        bound = (pd.read_csv(fe).set_index('id').reindex(ids[g])['first_effect_ms'] <= delay).mean() if os.path.isfile(fe) else np.nan
        rows.append(dict(model=model, tier=tier, delay_ms=delay, n_gate=int(g.sum()), bound_current=bound,
                         detect=det.mean(), detect_std=det.std(ddof=1) if len(det) > 1 else 0,
                         detect_permanent=(pred[:, g & ~inter] == 1).mean(), detect_intermittent=(pred[:, g & inter] == 1).mean(),
                         false_gate=(pred[:, ~g] == 1).mean(), acc_other=(pred[:, ~g] == y[~g]).mean()))
    df = pd.DataFrame(rows).sort_values(['tier', 'model', 'delay_ms']); os.makedirs(TAB, exist_ok=True)
    df.to_csv(os.path.join(TAB, f'{out_dir}_latency.csv'), index=False)
    return df


def observability(out_dir='main', models=('fmanet', 'xgb', 'rules'), keys=('blind', 'severity')):
    """Recall of the two parametric faults against severity and load (pooled over seeds and the listed sets)."""
    runs = load_runs(out_dir); man = fm.manifest(); rows = []
    val = pd.read_csv(os.path.join(TAB, 'validation_population.csv')).set_index('id')
    for tier, model in itertools.product('MES', models):
        parts = [probs(runs, model, tier, k) for k in keys]; parts = [p for p in parts if p[0] is not None]
        if not parts: continue
        n = min(p[0].shape[0] for p in parts)
        pred = np.concatenate([p[0][:n].argmax(2) for p in parts], 1); y = np.concatenate([p[1] for p in parts]); ids = np.concatenate([p[2] for p in parts])
        loss = val.reindex(ids)['loss_W'].values; sev = man.loc[ids, 'severity'].values
        lb = [0, 250, 500, 5000]
        for c, sb in ((3, [0.6, 1.5, 2.5, 4.0, 8.0]), (2, [0.0, 0.08, 0.16, 0.3, 0.51])):
            for i, j in itertools.product(range(len(sb) - 1), range(len(lb) - 1)):
                k = (y == c) & (sev > sb[i]) & (sev <= sb[i + 1]) & (loss > lb[j]) & (loss <= lb[j + 1])
                if k.sum() < 3: continue
                rows.append(dict(tier=tier, model=model, label=fm.CLASSES[c], sev_lo=sb[i], sev_hi=sb[i + 1], loss_lo=lb[j], loss_hi=lb[j + 1],
                                 n=int(k.sum()), recall=(pred[:, k] == c).mean(), detect=(pred[:, k] > 0).mean()))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(TAB, f'{out_dir}_observability.csv'), index=False)
    return df


def cooling_breakdown(out_dir='main', models=('fmanet', 'xgb'), key='blind'):
    """Recall of the cooling class by quartile of coolant flow and of mechanical power, and healthy->cooling false alarms by power."""
    runs = load_runs(out_dir); man = fm.manifest(); rows = []
    for tier, model in itertools.product('MES', models):
        P, y, ids = probs(runs, model, tier, key)
        if P is None: continue
        m = man.loc[ids]; pred = P.argmax(2); pw = (m.torque.abs() * m.rpm.abs() / 9549.3).values; fl = m.flow_lpm.values
        k = y == 3; h = y == 0
        for name, v, sel, hit in (('flow', fl, k, 3), ('power', pw, k, 3), ('healthy_power', pw, h, 3)):
            q = pd.qcut(v[sel], 4, labels=False); r = (pred[:, sel] == hit).mean(0)
            for i in range(4):
                rows.append(dict(tier=tier, model=model, by=name, quartile=i + 1, lo=v[sel][q == i].min(), hi=v[sel][q == i].max(), n=int((q == i).sum()), rate=r[q == i].mean()))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(TAB, f'{out_dir}_cooling_breakdown.csv'), index=False)
    return df


def variants_table(tags, name, key='blind', base='main'):
    """Blind-set results of models retrained on data-set variants, next to the base data set."""
    rows = []
    for tag in ['base'] + list(tags):
        d = os.path.join(RES, base if tag == 'base' else 'variant_' + tag)
        if not os.path.isdir(d): continue
        df = summary_table(base if tag == 'base' else 'variant_' + tag, key); df.insert(0, 'tag', tag); rows.append(df)
    df = pd.concat(rows, ignore_index=True)
    keep = ['tag', 'tier', 'model', 'seeds', 'acc_mean', 'acc_std', 'f1_mean', 'f1_std', 'acc3_mean', 'acc3_std'] + [c for c in df.columns if c.startswith(('rec_', 'prec_'))]
    df = df[keep]; df.to_csv(os.path.join(TAB, f'{name}.csv'), index=False)
    return df


def datasize_table(fracs=('0.125', '0.25', '0.5'), key='blind'):
    """Blind-set results versus the fraction of the training scenarios."""
    rows = []
    for f in fracs:
        if not os.path.isdir(os.path.join(RES, 'datasize_' + f)): continue
        d = summary_table('datasize_' + f, key); d['frac'] = float(f); rows.append(d)
    d = summary_table('main', key); d['frac'] = 1.0
    rows.append(d[d.model.isin(['fmanet', 'concat_matched', 'physics_only', 'xgb']) & d.tier.isin(['M', 'S'])])
    d = pd.concat(rows, ignore_index=True)
    d = d[['frac', 'tier', 'model', 'seeds', 'acc_mean', 'acc_std', 'f1_mean', 'acc3_mean', 'rec_rds_aging', 'rec_cooling_degradation']]
    d.to_csv(os.path.join(TAB, 'datasize.csv'), index=False)
    return d


def latency_vds_flag(delays=('0.25', '0.5', '1', '2', '3', '5', '8')):
    """Gate-open detection by a single threshold on the on-state voltage samples (tier S), without a classifier:
    alarm if any switch shows body-diode conduction while commanded on, or a desaturation sample, in the 3-ms window."""
    rows = []; man = fm.manifest()
    for d_ in delays:
        d = fm.load_set('lat_' + d_, 'blind')
        if d is None: continue
        n = [str(x) for x in d['feat_names']]
        rev = [i for i, x in enumerate(n) if x.startswith('vds_rev_frac')]; des = [i for i, x in enumerate(n) if x.startswith('desat_frac')]
        y = d['y']; X = d['feat']; m = man.loc[d['ids']]
        f_rev = (X[:, rev] > 0).any(1); f_any = f_rev | (X[:, des] > 0).any(1); g = y == 1; inter = m.fault_duty.values < 1
        rows.append(dict(delay_ms=float(d_), n_gate=int(g.sum()), det_rev=f_rev[g].mean(), det_any=f_any[g].mean(), det_any_perm=f_any[g & ~inter].mean(),
                         det_any_int=f_any[g & inter].mean(), false_any=f_any[~g].mean(), n_other=int((~g).sum())))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(TAB, 'latency_vds_flag.csv'), index=False)
    return df


def robust_table(out_dirs=('robust', 'robust_aug')):
    """Blind-set results with perturbed sensor data, for models trained on the nominal population ('robust') and on a
    population with randomised sensor quality ('robust_aug'). far: share of the held-out healthy scenarios (blind and
    healthy_extra, all seeds) for which any fault is reported; far_gate: the same for the gate-open class."""
    rows = []
    for od in out_dirs:
        runs = load_runs(od)
        tags = sorted({f[2:].split(':')[0] for _, z in runs.values() for f in z.files if f.endswith(':blind')})
        for (tier, model), tag in itertools.product(sorted({(t, m) for m, t, _ in runs}), tags):
            P, y, _ = probs(runs, model, tier, tag + ':blind')
            if P is None: continue
            pred = P.argmax(2); acc = (pred == y).mean(1); Ph, _, _ = probs(runs, model, tier, tag + ':healthy_extra')
            H = pred[:, y == 0] if Ph is None else np.concatenate([pred[:, y == 0], Ph.argmax(2)], 1)
            row = dict(train=od, tier=tier, model=model, tag=tag, seeds=len(P), acc_mean=acc.mean(), acc_std=acc.std(ddof=1) if len(acc) > 1 else 0,
                       n_healthy=H.shape[1], far=(H > 0).mean(), far_gate=(H == 1).mean(), far_cooling=(H == 3).mean())
            for k, c in enumerate(fm.CLASSES): row[f'rec_{c}'] = (pred[:, y == k] == k).mean()
            rows.append(row)
    df = pd.DataFrame(rows); os.makedirs(TAB, exist_ok=True); df.to_csv(os.path.join(TAB, 'robust.csv'), index=False)
    return df


def fewshot_table():
    """Seed means of the three transfer protocols (fewshot.py) per set, and the paired difference to the zero-shot protocol."""
    r = pd.read_csv(os.path.join(TAB, 'fewshot.runs.csv'))
    w = r.pivot_table(index=['set', 'tier', 'model', 'k', 'seed'], columns='proto', values='acc').reset_index()
    w['d_recal'] = w.recal - w.zero; w['d_tune'] = w.tune - w.zero
    g = w.groupby(['set', 'tier', 'model', 'k'])[['zero', 'recal', 'tune', 'd_recal', 'd_tune']].agg(['mean', 'std'])
    g.columns = ['_'.join(c) for c in g.columns]; g = g.reset_index()
    n = r.groupby(['set', 'k']).n_test.first().reset_index(); g = g.merge(n, on=['set', 'k'])
    g.to_csv(os.path.join(TAB, 'fewshot_summary.csv'), index=False)
    return g


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'main'
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.float_format', lambda x: f'{x:.3f}')
    df = summary_table(out)
    cols = ['tier', 'model', 'seeds', 'acc_mean', 'acc_std', 'acc3_mean', 'f1_mean', 'ens_acc', 'nll', 'ece'] + [f'rec_{c}' for c in fm.CLASSES] + ['ref_minus', 'p_boot']
    print(df[[c for c in cols if c in df.columns]].sort_values(['tier', 'acc_mean'], ascending=[True, False]).to_string(index=False))
    s = set_accuracy(out)
    if len(s): print(s.pivot_table(index=['tier', 'model'], columns='set', values='acc_mean').to_string())
