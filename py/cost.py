"""Model cost: parameters, multiply-accumulate operations of one inference and
single-thread CPU latency (batch 1). Usage: python cost.py [tag]"""
import os, sys, time, json
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fm

MODELS = ['fmanet', 'reference', 'concat_matched', 'concat_plain', 'early', 'gmu', 'film', 'mmtm', 'lmf', 'xattn',
          'electrical_only', 'thermal_only', 'physics_only', 'fmanet_no_physics']


def count_macs(model, x):
    macs = [0]
    def conv(m, i, o): macs[0] += o.shape[-1] * m.out_channels * m.in_channels // m.groups * m.kernel_size[0]
    def lin(m, i, o): macs[0] += m.in_features * m.out_features
    def attn(m, i, o):                       # self-attention: projections + attention products
        L, E = i[0].shape[1], m.embed_dim; macs[0] += 4 * L * E * E + 2 * L * L * E
    hooks = []
    for m in model.modules():
        if isinstance(m, nn.Conv1d): hooks.append(m.register_forward_hook(conv))
        elif isinstance(m, nn.Linear) and not isinstance(m, nn.modules.linear.NonDynamicallyQuantizableLinear): hooks.append(m.register_forward_hook(lin))
        elif isinstance(m, nn.MultiheadAttention): hooks.append(m.register_forward_hook(attn))
    with torch.no_grad(): model(x)
    for h in hooks: h.remove()
    extra = sum(p.numel() for n, p in model.named_parameters() if n.startswith('lmf_f'))   # low-rank factors (einsum)
    extra += sum(b.numel() for n, b in model.named_buffers() if n.startswith('rp'))        # random projections
    return macs[0] + extra


def main(tag='base'):
    torch.set_num_threads(1); rows = []
    for tier in 'MES':
        d = fm.make_inputs(fm.load_set(tag, 'dev'), tier)
        dims = dict(fast=d['fast'].shape[1], slow=d['slow'].shape[1], feat=d['feat'].shape[1])
        x = {k: torch.from_numpy(d[k][:1]) for k in ('fast', 'slow', 'feat', 'op')}
        for name in MODELS:
            model = fm.build_model(name, dims).eval()
            n_par = sum(p.numel() for p in model.parameters())
            macs = count_macs(model, x)
            with torch.no_grad():
                for _ in range(30): model(x)
                t = []
                for _ in range(300):
                    t0 = time.perf_counter(); model(x); t.append(time.perf_counter() - t0)
            rows.append(dict(tier=tier, model=name, params=n_par, kB_float32=n_par * 4 / 1024, kMAC=macs / 1e3,
                             cpu_ms_median=1e3 * np.median(t), cpu_ms_p95=1e3 * np.quantile(t, 0.95)))
    df = pd.DataFrame(rows); out = os.path.join(fm.ROOT, 'results', 'tables'); os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, 'cost.csv'), index=False)
    return df


if __name__ == '__main__':
    pd.set_option('display.width', 200); pd.set_option('display.float_format', lambda v: f'{v:.2f}')
    print(main(sys.argv[1] if len(sys.argv) > 1 else 'base').to_string(index=False))
