"""Export everything the embedded timing benchmark needs (embedded/diag_bench/*.h):
device tables and observer matrices, feature scaling, FMANet weights (batch norm folded;
float32 and a fixed-point version of the convolutions), boosted trees, rule chain, and
test windows with reference outputs of the Python pipeline.
Usage: python export_embedded.py [--src archive_cj3] [--tier S] [--seed 0] [--eval-seeds 0,1,2,3,4]
  --src: folder that contains raw/, ds/ and results/ (default: the v3 data and results folders)
The script also writes results/tables/embedded_quant.csv: blind-set accuracy of the float
network (PyTorch), of the folded float forward pass and of the fixed-point forward pass."""
import argparse, json, os, pickle, sys
import numpy as np, pandas as pd, scipy.io as sio, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_dataset as bd, devdata as dd, fm

ROOT = fm.ROOT
OUT = os.path.join(ROOT, 'embedded', 'diag_bench')
CONVS = dict(e=((1, 1), (2, 1), (2, 1)), t=((1, 1), (1, 2), (1, 4)))     # (stride, dilation) of the three conv layers
QMAX, HEAD, SH = 32767, 16383, 30                                         # int16 activations, 2x headroom at calibration, multiplier shift
LOSS_DI, LOSS_NG = 2.0, 401                                               # grid of the period-averaged switching energies (A)


def carr(name, a, ctype='float', per_line=12):
    a = np.asarray(a).ravel()
    if ctype == 'float':
        body = [np.format_float_scientific(np.float32(v), unique=True, trim='0') + 'f' for v in a]
    else:
        body = [str(int(v)) for v in a]
    per_line = per_line if ctype == 'float' else 24
    lines = [', '.join(body[k:k + per_line]) for k in range(0, len(body), per_line)]
    return f'static const {ctype} {name}[{len(a)}] = {{\n' + ',\n'.join(lines) + '\n};\n'


def fold(w, b, bn):
    """Fold an eval-mode batch norm (gamma, beta, mean, var) into the preceding weight and bias."""
    g, beta, mu, var = bn
    s = g / np.sqrt(var + 1e-5)
    return w * s.reshape([-1] + [1] * (w.ndim - 1)), (b - mu) * s + beta


def folded_weights(sd):
    bn = lambda p: (sd[p + '.weight'], sd[p + '.bias'], sd[p + '.running_mean'], sd[p + '.running_var'])
    W = {}
    for br, convs in (('e', ((0, 1), (3, 4), (6, 7))), ('t', ((0, 1), (3, 4), (6, None)))):
        for k, (ci, bi) in enumerate(convs):
            w, b = sd[f'br.{br}.net.{ci}.weight'], sd[f'br.{br}.net.{ci}.bias']
            if bi is not None: w, b = fold(w, b, bn(f'br.{br}.net.{bi}'))
            W[f'{br}c{k + 1}'] = (w, b)
        W[f'{br}fc'] = (sd[f'br.{br}.fc.weight'], sd[f'br.{br}.fc.bias'])
    W['p1'] = fold(sd['br.p.net.0.weight'], sd['br.p.net.0.bias'], bn('br.p.net.1')); W['p2'] = (sd['br.p.net.4.weight'], sd['br.p.net.4.bias'])
    W['op'] = fold(sd['op.0.weight'], sd['op.0.bias'], bn('op.1'))
    for m in 'etp': W['g' + m] = (sd[f'gate.{m}.weight'], sd[f'gate.{m}.bias'])
    W['h1'] = fold(sd['head.0.weight'], sd['head.0.bias'], bn('head.1')); W['h2'] = (sd['head.4.weight'], sd['head.4.bias']); W['h3'] = (sd['head.7.weight'], sd['head.7.bias'])
    return W


def conv(x, w, b, br, k):
    s, d = CONVS[br][k]
    return F.conv1d(x, torch.from_numpy(np.asarray(w, np.float64)), None if b is None else torch.from_numpy(np.asarray(b, np.float64)),
                    stride=s, dilation=d, padding=d * (w.shape[2] // 2))


def branch_float(W, br, x, bs=100, amax=None):
    """Mean over time of the last conv layer (float64). amax: list collecting the largest activation per layer."""
    out = []
    for i in range(0, len(x), bs):
        h = torch.from_numpy(x[i:i + bs].astype(np.float64))
        for k in range(3):
            h = F.relu(conv(h, *W[f'{br}c{k + 1}'], br, k))
            if amax is not None: amax[k] = max(amax[k], float(h.max()))
        out.append(h.mean(-1).numpy())
    return np.concatenate(out)


def quantize_branch(W, br, x_train):
    """int8 weights (one scale per output channel), int16 activations (one scale per layer), int32 accumulators."""
    amax = [0.0, 0.0, 0.0]; branch_float(W, br, x_train, amax=amax)
    s_x = float(np.abs(x_train).max()) / HEAD
    Q = dict(s_in=s_x, layers=[])
    for k in range(3):
        w, b = W[f'{br}c{k + 1}']
        sw = np.abs(w).reshape(len(w), -1).max(1) / 127.0
        # a channel with (almost) vanishing weights would need a bias count beyond int32: coarsen its weight scale
        sw = np.maximum(sw, np.abs(b) / (s_x * 2.0 ** 28)); sw = np.maximum(sw, 1e-12)
        wq = np.rint(w / sw[:, None, None]).astype(np.int64); bq = np.rint(b / (sw * s_x)).astype(np.int64)
        assert np.abs(wq).max() <= 127 and np.abs(bq).max() < 2 ** 30, (br, k, np.abs(wq).max(), np.abs(bq).max())
        L = dict(wq=wq, bq=bq)
        if k < 2:
            s_y = amax[k] / HEAD; mult = np.rint(sw * s_x / s_y * 2 ** SH).astype(np.int64)
            assert mult.max() < 2 ** 31 and mult.min() >= 0, (br, k, mult.max(), mult.min())
            L['mult'] = mult; s_x = s_y
        else:
            L['oscale'] = sw * s_x                    # real value of one accumulator count
        Q['layers'].append(L)
    return Q


def branch_quant(Q, br, x, bs=100, stat=None):
    """Exact emulation of the integer arithmetic of the embedded implementation."""
    out = []
    for i in range(0, len(x), bs):
        h = np.clip(np.rint(x[i:i + bs].astype(np.float32) * np.float32(1.0 / Q['s_in'])), -QMAX, QMAX).astype(np.float64)
        for k, L in enumerate(Q['layers']):
            acc = conv(torch.from_numpy(h), L['wq'], L['bq'], br, k).numpy()          # integers in float64: exact below 2^53
            if stat is not None: stat['acc'] = max(stat.get('acc', 0), float(np.abs(acc).max()))
            a = np.maximum(acc, 0).astype(np.int64)
            if k < 2:
                h = np.minimum((a * L['mult'][None, :, None] + (1 << (SH - 1))) >> SH, QMAX)
                if stat is not None: stat['sat'] = stat.get('sat', 0) + int((h == QMAX).sum())
                h = h.astype(np.float64)
            else:
                out.append(a.sum(-1) * (L['oscale'][None] / a.shape[-1]))
    return np.concatenate(out)


def tail(W, me, mt, feat, op):
    relu = lambda v: np.maximum(v, 0); lin = lambda v, k: v @ W[k][0].T + W[k][1]
    ze, zt = relu(lin(me, 'efc')), relu(lin(mt, 'tfc')); zp = relu(lin(relu(lin(feat, 'p1')), 'p2')); o = relu(lin(op, 'op'))
    g = lambda m: 1.0 / (1.0 + np.exp(-lin(o, 'g' + m)))
    ze, zt, zp = ze * g('e'), zt * g('t'), zp * g('p')
    f = np.concatenate([ze, zt, zp, ze * zp, zt * zp], 1)
    return lin(relu(lin(relu(lin(f, 'h1')), 'h2')), 'h3')


def loss_tables():
    """Period averages of the datasheet model: linear interpolation in temperature commutes with the average
    over the fundamental period, so the loss of dd.nominal_device_loss follows from one table row per temperature."""
    c = np.cos(dd._PSI); hard = c > 0; grid = LOSS_DI * np.arange(LOSS_NG)
    eh = dd.EON + dd.EOFF
    th = np.array([[np.mean(np.interp(np.abs(i * c), dd.I_TBL, eh[r]) * hard) for i in grid] for r in range(4)])
    tr = np.array([[np.mean(np.interp(np.abs(i * c), dd.I_TBL, dd.EREC[r]) * ~hard) for i in grid] for r in range(4)])
    const = dict(M2=np.mean(c * c), M3=np.mean(np.abs(c) ** 3), H1=np.mean(~hard * np.abs(c)), H2=np.mean(~hard * c * c))
    return th, tr, const


def loss_tab(i_pk, vdc, fsw, t_ntc_k, th, tr, const):
    """Tabulated version of dd.nominal_device_loss (the algorithm of the embedded implementation)."""
    u = min(max(i_pk / LOSS_DI, 0.0), LOSS_NG - 1.0); k = min(int(u), LOSS_NG - 2); w = u - k
    h4 = th[:, k] + w * (th[:, k + 1] - th[:, k]); r4 = tr[:, k] + w * (tr[:, k + 1] - tr[:, k])
    g = 0.5 * (i_pk ** 2 * const['M2'] * (1 - 9.2e-5 * 400) + 9.2e-5 * i_pk ** 3 * const['M3'])
    pd_ = 2e-6 * fsw * (dd.DIODE_VF * i_pk * const['H1'] + dd.DIODE_RON * i_pk ** 2 * const['H2'])
    tj = t_ntc_k; p = 0.0
    for _ in range(3):
        p = np.interp(tj, dd.TJR, dd.RDS_T) * g + fsw * vdc / dd.VOFF * (np.interp(tj, dd.TJE, h4) + np.interp(tj, dd.TJE, r4)) + pd_
        tj = t_ntc_k + p * dd.R_JUNCTION_TO_NTC
    return p, tj


def xgb_arrays(xgb):
    df = xgb.get_booster().trees_to_dataframe()
    off, feat, thr, yes, no = [0], [], [], [], []
    for t, g in df.groupby('Tree', sort=True):
        g = g.sort_values('Node'); idx = {i: k for k, i in enumerate(g.ID)}
        for r in g.itertuples():
            leaf = r.Feature == 'Leaf'
            feat.append(-1 if leaf else int(r.Feature[1:])); thr.append(r.Gain if leaf else r.Split)
            yes.append(0 if leaf else idx[r.Yes]); no.append(0 if leaf else idx[r.No])
        off.append(len(feat))
    base = json.loads(xgb.get_booster().save_config())['learner']['learner_model_param']['base_score']
    base = np.array(json.loads(base.replace('E', 'e')) if base.startswith('[') else [float(base)] * 4, float)
    return np.array(off), np.array(feat), np.array(thr, np.float32), np.array(yes), np.array(no), base


def xgb_emulate(arr, x):
    off, feat, thr, yes, no, base = arr; m = base.astype(np.float32).copy(); x = x.astype(np.float32)
    for t in range(len(off) - 1):
        n = off[t]
        while feat[n] >= 0:
            n = off[t] + (yes[n] if x[feat[n]] < thr[n] else no[n])
        m[t % 4] += thr[n]
    e = np.exp(m - m.max()); return e / e.sum()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--src', default=None); ap.add_argument('--tier', default='S')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--eval-seeds', default='0,1,2,3,4')
    a = ap.parse_args()
    raw = os.path.join(ROOT, a.src, 'raw') if a.src else os.path.join(ROOT, 'data', 'raw')
    dsd = os.path.join(ROOT, a.src, 'ds') if a.src else os.path.join(ROOT, 'data', 'ds')
    res = os.path.join(ROOT, a.src, 'results', 'main') if a.src else os.path.join(ROOT, 'results', 'main')
    os.makedirs(OUT, exist_ok=True)
    tier = a.tier

    def load_set(name):
        z = np.load(os.path.join(dsd, 'base', name + '.npz')); d = {k: z[k] for k in z.files}
        lab = fm.manifest().loc[d['ids'], 'label'].values
        d['y'] = np.array([fm.CLASSES.index(l) for l in lab]); return d

    dev = fm.make_inputs(load_set('dev'), tier); tr_m, _ = fm.split_dev(dev['y'], 0)
    sub = {k: (v[tr_m] if isinstance(v, np.ndarray) else v) for k, v in dev.items()}
    norm = fm.Normalizer().fit(sub); xt = norm.apply(sub)
    blind_raw = load_set('blind'); blind = fm.make_inputs(blind_raw, tier); xb = norm.apply(blind)
    nfast, nslow, nfeat = blind['fast'].shape[1], blind['slow'].shape[1], blind['feat'].shape[1]
    cfg = dict(bd.DEFAULT); man = bd.load_manifest().set_index('id', drop=False)
    acc = lambda z: float((z.argmax(1) == xb['y']).mean())

    # ------------------------------------------------------------------ networks: fold, quantize, check
    rows = []; keep = None
    for seed in sorted({a.seed} | {int(s) for s in a.eval_seeds.split(',') if s != ''}):
        path = os.path.join(res, f'fmanet__{tier}__s{seed}.pt')
        if not os.path.isfile(path): continue
        ck = torch.load(path, weights_only=False); sd = {k: v.numpy().astype(np.float64) for k, v in ck['state'].items()}
        for k in ('fast', 'slow', 'feat', 'op'):           # the stored normalisation must be the one refitted here
            assert np.allclose(ck['norm_m'][k], norm.m[k]) and np.allclose(ck['norm_s'][k], norm.s[k])
        net = fm.build_model('fmanet', dict(fast=nfast, slow=nslow, feat=nfeat)); net.load_state_dict(ck['state']); net.eval()
        W = folded_weights(sd); Q = {br: quantize_branch(W, br, xt[key]) for br, key in (('e', 'fast'), ('t', 'slow'))}
        z_t = fm.predict(net, xb)
        z_f = tail(W, branch_float(W, 'e', xb['fast']), branch_float(W, 't', xb['slow']), xb['feat'].astype(np.float64), xb['op'].astype(np.float64))
        st = {}
        z_q = tail(W, branch_quant(Q['e'], 'e', xb['fast'], stat=st), branch_quant(Q['t'], 't', xb['slow'], stat=st), xb['feat'].astype(np.float64), xb['op'].astype(np.float64))
        assert st['acc'] < 2 ** 31, 'int32 accumulator overflow'
        rows.append(dict(tier=tier, seed=seed, n=len(z_t), acc_torch=acc(z_t), acc_folded=acc(z_f), acc_fixed=acc(z_q),
                         agree_fixed=float((z_q.argmax(1) == z_t.argmax(1)).mean()), max_dlogit_folded=float(np.abs(z_f - z_t).max()),
                         max_dlogit_fixed=float(np.abs(z_q - z_t).max()), mean_dlogit_fixed=float(np.abs(z_q - z_t).mean()),
                         acc_bits=float(np.log2(st['acc'])), saturated=st['sat']))
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()})
        if seed == a.seed: keep = (ck, net, W, Q, z_q)
    os.makedirs(os.path.join(ROOT, 'results', 'tables'), exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, 'results', 'tables', 'embedded_quant.csv'), index=False)
    ck, net, W, Q, z_q = keep

    # ------------------------------------------------------------------ parameters
    ob = bd._observer_matrices(cfg); th, trr, const = loss_tables()
    rng = np.random.default_rng(0); err = 0.0
    for _ in range(3000):
        args = (rng.uniform(0, 600), rng.uniform(600, 900), rng.choice([10e3, 15e3, 20e3]), rng.uniform(290, 420))
        p0 = dd.nominal_device_loss(*args, dead_time=1e-6); p1 = loss_tab(*args, th, trr, const)
        err = max(err, abs(p1[0] - p0[0]) / max(p0[0], 1.0), abs(p1[1] - p0[1]))
    print(f'tabulated loss model: max deviation from dd.nominal_device_loss {err:.2e} (relative loss / K)')
    assert err < 2e-3
    H = ['/* generated by py/export_embedded.py -- do not edit */\n#pragma once\n']
    H.append(f'#define DIAG_NFAST {blind["fast"].shape[2]}\n#define DIAG_NSLOW {blind["slow"].shape[2]}\n#define DIAG_NFEAT {nfeat}\n'
             f'#define DIAG_CFAST {nfast}\n#define DIAG_CSLOW {nslow}\n')
    H.append(carr('DD_TJR', dd.TJR)); H.append(carr('DD_RDS_T', dd.RDS_T)); H.append(carr('DD_TJE', dd.TJE))
    H.append(f'#define LOSS_NG {LOSS_NG}\n#define LOSS_INV_DI {1 / LOSS_DI:.9g}f\n' + ''.join(f'#define LOSS_{k} {v:.9g}f\n' for k, v in const.items()))
    H.append(carr('LOSS_HARD', th)); H.append(carr('LOSS_REC', trr))
    H.append(carr('OBS_PHI', ob['Phi'])); H.append(carr('OBS_GAM1', ob['Gam'].sum(1))); H.append(carr('OBS_X0', ob['Ainv_B'].sum(1))); H.append(carr('OBS_QSUM', ob['qsum']))
    H.append(f'#define OBS_ALPHA {1 - np.exp(-0.05 / cfg["ntc_tau"]):.9g}f\n#define OBS_NODE {cfg["ntc_node"] - 1}\n'
             f'#define DD_VOFF {dd.VOFF:.1f}f\n#define DD_DIODE_VF {dd.DIODE_VF}f\n#define DD_DIODE_RON {dd.DIODE_RON}f\n#define DD_R_J_NTC {dd.R_JUNCTION_TO_NTC:.9g}f\n'
             f'#define DD_KT {1.5 * dd.N_POLE_PAIRS * dd.PM:.9g}f\n#define DD_POLE_PAIRS {dd.N_POLE_PAIRS}\n#define CFG_VDS_CLAMP {cfg["vds_clamp"]}f\n#define CFG_VDS_REV {cfg["vds_rev_thr"]}f\n')
    for k in ('fast', 'slow', 'feat', 'op'):
        H.append(carr(f'NORM_{k.upper()}_M', norm.m[k])); H.append(carr(f'NORM_{k.upper()}_IS', 1.0 / norm.s[k]))
    open(os.path.join(OUT, 'diag_params.h'), 'w').write('\n'.join(H))

    # ------------------------------------------------------------------ FMANet weights
    H = ['/* generated by py/export_embedded.py -- FMANet, batch norm folded */\n#pragma once\n#include <stdint.h>\n']; n_par = 0
    for k, (w, b) in W.items():
        H.append(f'/* {k}: weight {w.shape} */'); H.append(carr(f'W_{k}', w)); H.append(carr(f'B_{k}', b)); n_par += w.size + b.size
    H.append(f'#define FMANET_PARAMS {n_par}\n')
    for br in 'et':                                   # fixed-point version of the convolutions
        H.append(f'#define Q_{br}_INV_SIN {1.0 / Q[br]["s_in"]:.9g}f\n')
        for k, L in enumerate(Q[br]['layers']):
            H.append(carr(f'QW_{br}c{k + 1}', L['wq'], 'int8_t')); H.append(carr(f'QB_{br}c{k + 1}', L['bq'], 'int32_t'))
            H.append(carr(f'QM_{br}c{k + 1}', L['mult'], 'int32_t') if k < 2 else carr(f'QS_{br}c3', L['oscale']))
    H.append(f'#define Q_SHIFT {SH}\n')
    open(os.path.join(OUT, 'diag_weights.h'), 'w').write('\n'.join(H))

    # ------------------------------------------------------------------ boosted trees
    with open(os.path.join(res, f'xgb__{tier}__s{a.seed}.pkl'), 'rb') as fh: xgb = pickle.load(fh)
    arr = xgb_arrays(xgb); off, feat, thr, yes, no, base = arr
    dmax = max(np.abs(xgb_emulate(arr, xb['feat'][i]) - xgb.predict_proba(xb['feat'][i:i + 1])[0]).max() for i in range(0, len(xb['y']), 8))
    print(f'tree arrays: max deviation of the class probabilities from the library {dmax:.2e}'); assert dmax < 1e-4
    H = ['/* generated by py/export_embedded.py -- gradient-boosted trees (leaf: feature -1, value in threshold) */\n#pragma once\n#include <stdint.h>\n']
    H.append(f'#define XGB_NTREE {len(off) - 1}\n#define XGB_NNODE {len(feat)}\n#define XGB_NCLASS 4\n')
    H.append(carr('XGB_BASE', base)); H.append(carr('XGB_OFF', off, 'uint16_t' if len(feat) < 65536 else 'uint32_t')); H.append(carr('XGB_FEAT', feat, 'int8_t'))
    H.append(carr('XGB_THR', thr)); H.append(carr('XGB_YES', yes, 'uint8_t')); H.append(carr('XGB_NO', no, 'uint8_t'))
    open(os.path.join(OUT, 'diag_trees.h'), 'w').write('\n'.join(H))

    # ------------------------------------------------------------------ rule chain
    with open(os.path.join(res, f'rules__{tier}__s{a.seed}.pkl'), 'rb') as fh: rc = pickle.load(fh)
    H = ['/* generated by py/export_embedded.py -- residual rule chain */\n#pragma once\n#include <stdint.h>\n']
    for key in ('gate', 'rds', 'cool'):
        one, two = rc.RES[key]
        cols = [(rc.names.index(n), 0) for n in one if n in rc.names] + [(rc.names.index(n), 1) for n in two if n in rc.names]
        H.append(f'#define RULE_N_{key.upper()} {len(cols)}\n#define RULE_TH_{key.upper()} {float(rc.th[key]):.9g}f\n')
        H.append(carr(f'RULE_COL_{key.upper()}', [c for c, _ in cols], 'uint8_t')); H.append(carr(f'RULE_ABS_{key.upper()}', [b for _, b in cols], 'uint8_t'))
    H.append(carr('RULE_MU', rc.mu)); H.append(carr('RULE_ISD', 1.0 / rc.sd))
    open(os.path.join(OUT, 'diag_rules.h'), 'w').write('\n'.join(H))

    # ------------------------------------------------------------------ test windows with reference outputs
    ids = blind['ids']; y = blind['y']; pick = []
    for c in range(4):                                   # first blind scenario of each class whose history contains a load change
        cand = [i for i in np.where(y == c)[0] if float(man.loc[ids[i]].hist_segments) > 1]
        pick.append(cand[0] if cand else int(np.where(y == c)[0][0]))
    H = ['/* generated by py/export_embedded.py -- test windows (blind set) with Python reference outputs */\n#pragma once\n', f'#define N_TESTS {len(pick)}\n']
    meta_rows = []
    for t, i in enumerate(pick):
        sid = int(ids[i]); row = next(r for r in man[man.id == sid].itertuples())
        rec = sio.loadmat(os.path.join(raw, 'blind', f's{sid:05d}.mat'), squeeze_me=True, struct_as_record=False)
        dr, rng = bd.sensor_draws(cfg, sid); fw = bd.fast_window(rec, row, cfg, dr, rng); sl = bd.slow_window(rec, row, cfg, dr, rng)
        fv, names, tiers, obs = bd.features(fw, sl, row, cfg, dr)
        assert np.allclose(fv, blind_raw['feat'][i], rtol=1e-5, atol=1e-6), 'feature mismatch with the stored data set'
        kk = fw['kk']
        par_low = int(np.median(np.abs(fw['vds_true'][kk % 2 == 0][:, 1::2])) < np.median(np.abs(fw['vds_true'][kk % 2 == 1][:, 1::2])))
        base_r = np.array([float(np.asarray(row.rds_base)[l]) * (1 + dr['rbase_err'][l]) for l in range(3)])
        one = {k: v[i:i + 1] for k, v in xb.items() if isinstance(v, np.ndarray) and k in ('fast', 'slow', 'feat', 'op', 'y')}
        logits = fm.predict(net, one)[0]; px = xgb.predict_proba(one['feat'])[0]; pr = int(rc.predict_proba(one['feat'])[0].argmax())
        H.append(f'/* test {t}: scenario {sid}, class {fm.CLASSES[y[i]]} */')
        for nm, arr_ in (('I', fw['i']), ('VREF', fw['vref']), ('VDC', fw['vdc']), ('IDC', fw['idc']), ('VDS', fw['vds']), ('ICTRL', fw['i_ctrl']), ('SL', sl)):
            H.append(carr(f'T{t}_{nm}', arr_))
        H.append(carr(f'T{t}_REF_FEAT', fv)); H.append(carr(f'T{t}_REF_FEATS', one['feat'][0])); H.append(carr(f'T{t}_REF_LOGIT', logits))
        H.append(carr(f'T{t}_REF_LOGITQ', z_q[i])); H.append(carr(f'T{t}_REF_XGB', px))
        cf = lambda v: f'{float(v):.9e}f'
        meta_rows.append(f'  {{ {{ {cf(row.rpm)}, {cf(row.torque)}, {cf(row.fsw)}, {cf(1.0 / np.mean(np.diff(fw["ts"])))}, {int(kk[0] % 2)}, {par_low}, '
                         f'{{ {cf(base_r[0])}, {cf(base_r[1])}, {cf(base_r[2])} }}, T{t}_I, T{t}_VREF, T{t}_VDC, T{t}_IDC, T{t}_VDS, T{t}_ICTRL, T{t}_SL }}, '
                         f'T{t}_REF_FEAT, T{t}_REF_FEATS, T{t}_REF_LOGIT, T{t}_REF_LOGITQ, T{t}_REF_XGB, {pr}, {int(y[i])}, {sid} }}')
        print(f'test {t}: scenario {sid} {fm.CLASSES[y[i]]:20s} fmanet {int(logits.argmax())} fixed {int(z_q[i].argmax())} xgb {int(px.argmax())} rules {pr}')
    H.append('static const diag_test_t TESTS[N_TESTS] = {\n' + ',\n'.join(meta_rows) + '\n};\n')
    open(os.path.join(OUT, 'diag_tests.h'), 'w').write('\n'.join(H))
    open(os.path.join(OUT, 'feat_names.txt'), 'w').write('\n'.join(names))
    macs = {}
    for br, L0 in (('e', blind['fast'].shape[2]), ('t', blind['slow'].shape[2])):
        L = L0
        for k in range(3):
            w = W[f'{br}c{k + 1}'][0]; s, d = CONVS[br][k]; L = (L + 2 * d * (w.shape[2] // 2) - d * (w.shape[2] - 1) - 1) // s + 1
            macs[f'{br}c{k + 1}'] = int(w.size * L)
    macs['dense'] = int(sum(W[k][0].size for k in W if 'c' not in k[1:]))
    info = dict(tier=tier, seed=a.seed, src=a.src or 'v3', params=int(n_par), trees=len(off) - 1, tree_nodes=len(feat), features=nfeat,
                mac=macs, mac_total=int(sum(macs.values())), loss_table_err=err, tests=[int(ids[i]) for i in pick])
    json.dump(info, open(os.path.join(OUT, 'export_info.json'), 'w'), indent=1)
    print(info)
    print({f: os.path.getsize(os.path.join(OUT, f)) // 1024 for f in os.listdir(OUT) if f.endswith('.h')}, 'KB')
