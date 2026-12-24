"""Models, training and evaluation of the v3 learning experiments (PyTorch)."""
import os, json, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSES = ['healthy', 'gate_open', 'rds_aging', 'cooling_degradation']
TIERS = {'M': ('M',), 'E': ('M', 'E'), 'S': ('M', 'E', 'S')}
_MAN = None


def manifest():
    global _MAN
    if _MAN is None:
        _MAN = pd.read_csv(os.path.join(ROOT, 'data', 'manifest_v3.csv')).set_index('id')
    return _MAN


def load_set(tag, name):
    path = os.path.join(ROOT, 'data', 'ds', tag, name + '.npz')
    if not os.path.isfile(path):
        return None
    z = np.load(path)
    d = {k: z[k] for k in z.files}
    lab = manifest().loc[d['ids'], 'label'].values
    d['y'] = np.array([CLASSES.index(l) if l in CLASSES else -1 for l in lab])
    return d


def make_inputs(d, tier):
    """Select the signals of a sensor tier. Slow channels are expressed as the
    rise above the measured coolant inlet temperature."""
    fast = d['fast'][:, :{'M': 7, 'E': 8, 'S': 14}[tier]]      # S adds the six sampled on-state voltages
    if tier == 'S' and VDS_BLANK:                # off-state samples sit at the sensing clamp: blank them
        fast = fast.copy(); v = fast[:, 8:14]; v[np.abs(v) > 3.5] = 0.0
    s = d['slow']; cin = s[:, 3:4]
    slow = [s[:, 0:3] - cin, cin, s[:, 4:5]]
    if USE_OBS and s.shape[1] >= 10:             # residual against the nominal thermal observer
        slow.append(s[:, 0:3] - cin - s[:, 6:9])
    if tier != 'M':
        slow.append(s[:, 5:6] - cin)
        if USE_OBS and s.shape[1] >= 10:
            slow.append(s[:, 5:6] - cin - s[:, 9:10])
    slow = np.concatenate(slow, 1)
    names = [str(n) for n in d['feat_names']]
    keep = np.isin(d['feat_tiers'], TIERS[tier])
    feat = d['feat'][:, keep]
    op = d['feat'][:, [names.index('speed_rpm'), names.index('torque_cmd_Nm')]]
    return dict(fast=fast.astype(np.float32), slow=slow.astype(np.float32), feat=feat.astype(np.float32),
                op=op.astype(np.float32), y=d['y'], ids=d['ids'], feat_names=[n for n, k in zip(names, keep) if k])


FEAT_MODE = os.environ.get('FM_FEAT_MODE', 'healthy')
VDS_BLANK = os.environ.get('FM_VDS_BLANK', '1') == '1'
USE_OBS = os.environ.get('FM_USE_OBS', '1') == '1'   # observer-residual channels in the thermal branch


class Normalizer:
    """Signals and operating point: z-score with training statistics. Feature vector
    ('healthy' mode): residual scaling, i.e. deviation from the healthy training
    population in units of its standard deviation, compressed by asinh so that very
    large fault signatures stay bounded."""
    def __init__(self, feat_mode=None):
        self.feat_mode = feat_mode or FEAT_MODE

    def fit(self, x):
        self.m = {k: x[k].mean((0, 2), keepdims=True) for k in ('fast', 'slow')}
        self.s = {k: x[k].std((0, 2), keepdims=True) for k in ('fast', 'slow')}
        self.m['op'] = x['op'].mean(0, keepdims=True); self.s['op'] = x['op'].std(0, keepdims=True)
        f = x['feat'][x['y'] == 0] if self.feat_mode != 'all' else x['feat']
        self.m['feat'] = f.mean(0, keepdims=True); self.s['feat'] = f.std(0, keepdims=True)
        for k in self.s:
            self.s[k] = np.where(self.s[k] < 1e-6, 1.0, self.s[k])
        return self

    def apply(self, x):
        out = dict(x)
        for k in ('fast', 'slow', 'feat', 'op'):
            out[k] = ((x[k] - self.m[k]) / self.s[k]).astype(np.float32)
        if self.feat_mode == 'healthy':
            out['feat'] = np.arcsinh(out['feat'] / 2.0).astype(np.float32)
        elif self.feat_mode == 'healthy_clip':
            out['feat'] = np.clip(out['feat'], -8, 8)
        return out


def split_dev(y, seed=0, val_frac=0.2):
    rng = np.random.default_rng(seed); val = np.zeros(len(y), bool)
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0]); val[idx[:int(round(val_frac * len(idx)))]] = True
    return ~val, val


# ----------------------------------------------------------------- branches
def conv_bn(cin, cout, k, stride=1, dil=1, bn=True):
    layers = [nn.Conv1d(cin, cout, k, stride=stride, dilation=dil, padding=dil * (k // 2))]
    if bn: layers.append(nn.BatchNorm1d(cout))
    layers.append(nn.ReLU())
    return layers


class EBranch(nn.Module):
    def __init__(self, cin, latent=48, drop=0.12):
        super().__init__()
        self.net = nn.Sequential(*conv_bn(cin, 32, 9), *conv_bn(32, 64, 7, 2), *conv_bn(64, 96, 5, 2))
        self.fc = nn.Linear(96, latent); self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(F.relu(self.fc(self.net(x).mean(-1))))


class TBranch(nn.Module):
    def __init__(self, cin, latent=48, drop=0.12, w=(24, 48, 64)):
        super().__init__()
        self.net = nn.Sequential(*conv_bn(cin, w[0], 11), *conv_bn(w[0], w[1], 7, dil=2), *conv_bn(w[1], w[2], 5, dil=4, bn=False))
        self.fc = nn.Linear(w[2], latent); self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(F.relu(self.fc(self.net(x).mean(-1))))


class PBranch(nn.Module):
    def __init__(self, nin, latent=48, hidden=96, d1=0.15, d2=0.12):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(nin, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(d1),
                                 nn.Linear(hidden, latent), nn.ReLU(), nn.Dropout(d2))

    def forward(self, x):
        return self.net(x)


def head(width, n_cls, hidden=None):
    hidden = hidden or width
    return nn.Sequential(nn.Linear(width, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(0.35),
                         nn.Linear(hidden, 64), nn.ReLU(), nn.Dropout(0.20), nn.Linear(64, n_cls))


# ------------------------------------------------------------------- models
class FusionNet(nn.Module):
    """FMANet and all latent-level fusion baselines.
    cond: 'gate' (operating-point sigmoid gates), 'zero' (same parameters, the
          operating point replaced by zeros), 'film', 'concat' (operating-point
          latent appended), 'none'
    inter: tuple of modality pairs, e.g. (('e','p'),('t','p'))
    inter_type: 'product' or 'random' (fixed random projection of the pair)
    fusion: 'concat', 'gmu', 'mmtm', 'lmf', 'xattn'
    """

    def __init__(self, dims, n_cls=4, cond='gate', inter=(('e', 'p'), ('t', 'p')), inter_type='product',
                 fusion='concat', latent=48, mods=('e', 't', 'p')):
        super().__init__()
        self.cond, self.inter, self.inter_type, self.fusion, self.mods, L = cond, tuple(inter), inter_type, fusion, mods, latent
        self.br = nn.ModuleDict()
        if 'e' in mods: self.br['e'] = EBranch(dims['fast'], L)
        if 't' in mods: self.br['t'] = TBranch(dims['slow'], L)
        if 'p' in mods: self.br['p'] = PBranch(dims['feat'], L)
        if cond in ('gate', 'zero', 'film', 'concat'):
            self.op = nn.Sequential(nn.Linear(2, 32), nn.BatchNorm1d(32), nn.ReLU())
        if cond in ('gate', 'zero'):
            self.gate = nn.ModuleDict({m: nn.Linear(32, L) for m in mods})
        if cond == 'film':
            self.film = nn.ModuleDict({m: nn.Linear(32, 2 * L) for m in mods})
        if inter_type == 'random':
            g = torch.Generator().manual_seed(12345)
            for k, _ in enumerate(self.inter):
                self.register_buffer(f'rp{k}', torch.randn(2 * L, L, generator=g) / np.sqrt(2 * L))
        n_tok = len(mods)
        if fusion == 'concat':
            width = L * (n_tok + len(self.inter))
        elif fusion == 'gmu':
            self.gmu_h = nn.ModuleDict({m: nn.Linear(L, L) for m in mods}); self.gmu_z = nn.Linear(L * n_tok, L * n_tok); width = L
        elif fusion == 'mmtm':
            self.mm_sq = nn.Linear(L * n_tok, L * n_tok // 4); self.mm_ex = nn.ModuleDict({m: nn.Linear(L * n_tok // 4, L) for m in mods}); width = L * n_tok
        elif fusion == 'lmf':
            self.rank, self.lmf_out = 8, 96
            self.lmf_f = nn.ParameterDict({m: nn.Parameter(torch.randn(self.rank, L + 1, self.lmf_out) * 0.1) for m in mods})
            self.lmf_w = nn.Parameter(torch.ones(self.rank) / self.rank); width = self.lmf_out
        elif fusion == 'xattn':
            self.tok = nn.Parameter(torch.zeros(1, n_tok + 1, L)); nn.init.normal_(self.tok, std=0.02)
            self.attn = nn.TransformerEncoderLayer(L, 4, 96, dropout=0.1, batch_first=True); width = L * (n_tok + 1)
            self.op_tok = nn.Linear(32, L) if cond == 'concat' else None
        if cond == 'concat' and fusion != 'xattn':
            width += 32
        self.width = width
        self.head = head(width, n_cls)

    def latents(self, x):
        z = {}
        if 'e' in self.mods: z['e'] = self.br['e'](x['fast'])
        if 't' in self.mods: z['t'] = self.br['t'](x['slow'])
        if 'p' in self.mods: z['p'] = self.br['p'](x['feat'])
        o = None
        if self.cond in ('gate', 'zero', 'film', 'concat'):
            o = self.op(torch.zeros_like(x['op']) if self.cond == 'zero' else x['op'])
        if self.cond in ('gate', 'zero'):
            self.last_gates = {m: torch.sigmoid(self.gate[m](o)) for m in self.mods}
            z = {m: z[m] * self.last_gates[m] for m in self.mods}
        elif self.cond == 'film':
            for m in self.mods:
                gb = self.film[m](o); L = z[m].shape[1]
                z[m] = z[m] * (1 + gb[:, :L]) + gb[:, L:]
        return z, o

    def forward(self, x):
        z, o = self.latents(x)
        parts = [z[m] for m in self.mods]
        if self.fusion == 'concat':
            for k, (a, b) in enumerate(self.inter):
                if self.inter_type == 'product':
                    parts.append(z[a] * z[b])
                else:
                    parts.append(torch.cat([z[a], z[b]], 1) @ getattr(self, f'rp{k}'))
            f = torch.cat(parts, 1)
        elif self.fusion == 'gmu':
            cat = torch.cat(parts, 1); n = len(parts)
            g = torch.softmax(self.gmu_z(cat).view(-1, n, cat.shape[1] // n), 1)
            f = sum(g[:, k] * torch.tanh(self.gmu_h[m](z[m])) for k, m in enumerate(self.mods))
        elif self.fusion == 'mmtm':
            s = F.relu(self.mm_sq(torch.cat(parts, 1)))
            f = torch.cat([z[m] * 2 * torch.sigmoid(self.mm_ex[m](s)) for m in self.mods], 1)
        elif self.fusion == 'lmf':
            f = None
            for m in self.mods:
                zm = torch.cat([z[m], torch.ones_like(z[m][:, :1])], 1)
                pm = torch.einsum('bl,rlo->bro', zm, self.lmf_f[m])
                f = pm if f is None else f * pm
            f = torch.einsum('bro,r->bo', f, self.lmf_w)
        elif self.fusion == 'xattn':
            extra = self.op_tok(o) if self.op_tok is not None else torch.zeros_like(parts[0])
            t = torch.stack(parts + [extra], 1) + self.tok
            f = self.attn(t).flatten(1)
        if self.cond == 'concat' and self.fusion != 'xattn':
            f = torch.cat([f, o], 1)
        return self.head(f)


class ReferenceFusion(nn.Module):
    """Concatenation fusion of the first submission (reference model)."""

    def __init__(self, dims, n_cls=4):
        super().__init__()
        self.e = EBranch(dims['fast'], 64, 0.0); self.t = TBranch(dims['slow'], 32, 0.0, (16, 32, 48))
        self.p = PBranch(dims['feat'], 32, 64, 0.20, 0.0)
        self.head = nn.Sequential(nn.Linear(128, 96), nn.BatchNorm1d(96), nn.ReLU(), nn.Dropout(0.35), nn.Linear(96, n_cls))

    def forward(self, x):
        return self.head(torch.cat([self.e(x['fast']), self.t(x['slow']), self.p(x['feat'])], 1))


class EarlyFusion(nn.Module):
    """Input-level fusion: slow channels resampled to the fast length and the
    scalar features repeated along time, one CNN over the stacked channels."""

    def __init__(self, dims, n_cls=4):
        super().__init__()
        self.e = EBranch(dims['fast'] + dims['slow'] + dims['feat'] + 2, 144); self.head = head(144, n_cls)

    def forward(self, x):
        n = x['fast'].shape[-1]
        s = F.interpolate(x['slow'], size=n, mode='linear', align_corners=True)
        p = torch.cat([x['feat'], x['op']], 1).unsqueeze(-1).expand(-1, -1, n)
        return self.head(self.e(torch.cat([x['fast'], s, p], 1)))


def build_model(name, dims):
    EP, TP, ET = ('e', 'p'), ('t', 'p'), ('e', 't')
    table = {
        'fmanet': dict(),
        'fmanet_zero_cond': dict(cond='zero'),
        'fmanet_no_inter': dict(inter=()),
        'fmanet_random_proj': dict(inter_type='random'),
        'fmanet_plus_et': dict(inter=(EP, TP, ET)),
        'fmanet_only_et': dict(inter=(ET,)),
        'fmanet_ep_only': dict(inter=(EP,)),
        'fmanet_tp_only': dict(inter=(TP,)),
        'concat_matched': dict(cond='concat', inter=()),
        'concat_plain': dict(cond='none', inter=()),
        'film': dict(cond='film', inter=()),
        'gmu': dict(cond='concat', inter=(), fusion='gmu'),
        'mmtm': dict(cond='concat', inter=(), fusion='mmtm'),
        'lmf': dict(cond='concat', inter=(), fusion='lmf'),
        'xattn': dict(cond='concat', inter=(), fusion='xattn'),
        'electrical_only': dict(cond='concat', inter=(), mods=('e',)),
        'thermal_only': dict(cond='concat', inter=(), mods=('t',)),
        'physics_only': dict(cond='concat', inter=(), mods=('p',)),
        'fmanet_no_physics': dict(inter=(ET,), mods=('e', 't')),
    }
    if name in ('fmanet_no_mask',):
        return FusionNet(dims)
    if name == 'reference':
        return ReferenceFusion(dims)
    if name == 'early':
        return EarlyFusion(dims)
    return FusionNet(dims, **table[name])


# ----------------------------------------------------------------- training
def to_t(x, idx=None):
    return {k: torch.from_numpy(x[k] if idx is None else x[k][idx]) for k in ('fast', 'slow', 'feat', 'op')}


@torch.no_grad()
def predict(model, x, bs=256):
    model.eval(); out = []
    for i in range(0, len(x['y']), bs):
        out.append(model(to_t(x, slice(i, i + bs))))
    return torch.cat(out).numpy() if out else np.zeros((0, len(CLASSES)), np.float32)


def train_model(name, tr, va, seed, mask_p=0.30, epochs=90, bs=32, lr=5e-4, wd=7e-4, patience=12, augment=None, verbose=False,
                sched='step', min_epochs=0, class_weight=False):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    dims = dict(fast=tr['fast'].shape[1], slow=tr['slow'].shape[1], feat=tr['feat'].shape[1])
    model = build_model(name, dims)
    if name == 'fmanet_no_mask' or not isinstance(model, FusionNet) or len(getattr(model, 'mods', ())) < 3:
        mask_p = 0.0
    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    other = [p for n, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.Adam([dict(params=decay, weight_decay=wd), dict(params=other, weight_decay=0.0)], lr=lr)
    if sched == 'step':
        sched = torch.optim.lr_scheduler.StepLR(opt, 18, 0.35)
    elif sched == 'cos':
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, lr * 0.02)
    else:
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 1.0)
    cw = None
    if class_weight:
        cnt = np.bincount(tr['y'], minlength=len(CLASSES)).astype(np.float64)
        cw = torch.tensor(cnt.sum() / (len(CLASSES) * np.maximum(cnt, 1)), dtype=torch.float32)
    ytr = torch.from_numpy(tr['y']).long(); yva = torch.from_numpy(va['y']).long()
    best, best_state, bad, n = np.inf, None, 0, len(ytr)
    for ep in range(epochs):
        model.train(); perm = rng.permutation(n)
        for i in range(0, n - 1, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2: continue
            xb = to_t(tr, idx)
            if augment is not None: xb = augment(xb, rng)
            if mask_p > 0:                      # at most one whole modality masked per sample
                hit = rng.random(len(idx)) < mask_p; which = rng.integers(0, 3, len(idx))
                for k, key in enumerate(('fast', 'slow', 'feat')):
                    m = torch.from_numpy(hit & (which == k))
                    if m.any(): xb[key] = xb[key].clone(); xb[key][m] = 0
            loss = F.cross_entropy(model(xb), ytr[idx], weight=cw)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        sched.step()
        vl = F.cross_entropy(torch.from_numpy(predict(model, va)), yva).item()
        if verbose: print(ep, round(vl, 4))
        if vl < best - 1e-5:
            best, bad = vl, 0; best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience and ep + 1 >= min_epochs: break
    model.load_state_dict(best_state)
    return model, dict(val_loss=best, epochs=ep + 1, params=sum(p.numel() for p in model.parameters()))


# ------------------------------------------------------------------ metrics
def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def ece_score(p, y, bins=10, equal_mass=False):
    conf, pred = p.max(1), p.argmax(1); corr = (pred == y).astype(float)
    edges = np.quantile(conf, np.linspace(0, 1, bins + 1)) if equal_mass else np.linspace(0, 1, bins + 1)
    edges[0], edges[-1] = -1e-9, 1 + 1e-9; e = 0.0
    for b in range(bins):
        m = (conf > edges[b]) & (conf <= edges[b + 1])
        if m.any(): e += m.mean() * abs(corr[m].mean() - conf[m].mean())
    return e


def metrics(p, y, n_cls=4):
    pred = p.argmax(1); cm = np.zeros((n_cls, n_cls), int)
    for t, q in zip(y, pred): cm[t, q] += 1
    rec = np.diag(cm) / np.maximum(cm.sum(1), 1); prec = np.diag(cm) / np.maximum(cm.sum(0), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    onehot = np.eye(n_cls)[y]; pc = np.clip(p, 1e-12, 1)
    return dict(acc=float((pred == y).mean()), bal_acc=float(rec.mean()), macro_f1=float(f1.mean()),
                nll=float(-np.mean(np.log(pc[np.arange(len(y)), y]))), brier=float(np.mean(((p - onehot) ** 2).sum(1))),
                ece=float(ece_score(p, y)), ece_mass=float(ece_score(p, y, equal_mass=True)),
                recall=rec.tolist(), precision=prec.tolist(), f1=f1.tolist(), cm=cm.tolist())
