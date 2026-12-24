/* Embedded implementation of the diagnosis chain (see diag.h). Mirrors py/build_dataset.py (features,
 * thermal_observer), py/fm.py (make_inputs, Normalizer, FusionNet) and py/run.py (RuleChain). */
#include <math.h>
#include <string.h>
#include "diag.h"
#include "diag_params.h"
#include "diag_weights.h"
#include "diag_trees.h"
#include "diag_rules.h"

#define NF DIAG_NFAST
#define NS DIAG_NSLOW
#define K2 41                              /* samples of the last 2 s at 20 Hz */
#define SQRT2 1.41421356f
#define SQRT3 1.73205081f
#define BUFN 17280                         /* largest activation tensor: 32 x 540 = 64 x 270 */

static union { float f[BUFN]; int16_t q[BUFN]; } bufA, bufB;
static float s_imag[NF], s_vmag[NF], s_pow[NF];
static float s_hat[3 * NS], s_fl[NS];

static float maxf(float a, float b) { return a > b ? a : b; }

/* np.interp: piecewise linear, clamped at the ends */
static float interp1(const float *xp, const float *fp, int n, float x)
{
    int k = 0;
    if (x <= xp[0]) return fp[0];
    if (x >= xp[n - 1]) return fp[n - 1];
    while (x > xp[k + 1]) k++;
    return fp[k] + (x - xp[k]) * (fp[k + 1] - fp[k]) / (xp[k + 1] - xp[k]);
}

static float rds_nominal(float tj_k, float i_abs)
{
    return interp1(DD_TJR, DD_RDS_T, 7, tj_k) * (1.0f + 9.2e-5f * (i_abs - 400.0f));
}

/* Loss of one switch position for a sinusoidal phase current of peak i_pk (datasheet model, nominal
 * on-resistance); period averages of the switching energies are tabulated per temperature row. */
static float nominal_loss(float i_pk, float vdc, float fsw, float t_ntc_k, float *tj_out)
{
    float h4[4], r4[4], u = i_pk * LOSS_INV_DI, w, g, pd, tj = t_ntc_k, p = 0.0f, i2 = i_pk * i_pk;
    int k, r, it;
    if (u < 0.0f) u = 0.0f;
    if (u > (float)(LOSS_NG - 1)) u = (float)(LOSS_NG - 1);
    k = (int)u; if (k > LOSS_NG - 2) k = LOSS_NG - 2;
    w = u - (float)k;
    for (r = 0; r < 4; r++) {
        h4[r] = LOSS_HARD[r * LOSS_NG + k] + w * (LOSS_HARD[r * LOSS_NG + k + 1] - LOSS_HARD[r * LOSS_NG + k]);
        r4[r] = LOSS_REC[r * LOSS_NG + k] + w * (LOSS_REC[r * LOSS_NG + k + 1] - LOSS_REC[r * LOSS_NG + k]);
    }
    g = 0.5f * (i2 * LOSS_M2 * (1.0f - 9.2e-5f * 400.0f) + 9.2e-5f * i2 * i_pk * LOSS_M3);
    pd = 2e-6f * fsw * (DD_DIODE_VF * i_pk * LOSS_H1 + DD_DIODE_RON * i2 * LOSS_H2);
    for (it = 0; it < 3; it++) {
        p = interp1(DD_TJR, DD_RDS_T, 7, tj) * g + fsw * vdc / DD_VOFF * (interp1(DD_TJE, h4, 4, tj) + interp1(DD_TJE, r4, 4, tj)) + pd;
        tj = t_ntc_k + p * DD_R_J_NTC;
    }
    if (tj_out) *tj_out = tj;
    return p;
}

/* Nominal thermal observer over the slow window: predicted NTC rise (3, NS) and coolant rise (NS). */
static void thermal_observer(const float *sl, float i_pk_end, float vdc, float fsw, float *hat, float *fl)
{
    float x[12], xn[12], y[3], tq_end = sl[4 * NS + NS - 1], sgn = tq_end < 0.0f ? -1.0f : 1.0f;
    float key_i = -1.0f, key_t = -1.0f, p = 0.0f, p_prev = 0.0f;
    int k, a, b;
    for (k = 0; k < NS; k++) {
        float iq = fabsf((sl[4 * NS + k] - tq_end) / DD_KT + sgn * i_pk_end);
        float ki = rintf(iq * 10.0f) * 0.1f;
        float kt = rintf((sl[k] + sl[NS + k] + sl[2 * NS + k]) / 3.0f) + 273.15f;
        if (ki != key_i || kt != key_t) { p = nominal_loss(ki, vdc, fsw, kt, 0); key_i = ki; key_t = kt; }
        if (k == 0) {
            for (a = 0; a < 12; a++) x[a] = OBS_X0[a] * p;
            for (a = 0; a < 3; a++) y[a] = x[4 * a + OBS_NODE];
        } else {
            for (a = 0; a < 12; a++) {
                float s = OBS_GAM1[a] * p_prev;
                for (b = 0; b < 12; b++) s += OBS_PHI[a * 12 + b] * x[b];
                xn[a] = s;
            }
            memcpy(x, xn, sizeof x);
            for (a = 0; a < 3; a++) y[a] += OBS_ALPHA * (x[4 * a + OBS_NODE] - y[a]);
        }
        for (a = 0; a < 3; a++) hat[a * NS + k] = y[a];
        { float s = 0.0f; for (b = 0; b < 12; b++) s += OBS_QSUM[b] * x[b]; fl[k] = s; }
        p_prev = p;
    }
}

void diag_features(const diag_window_t *w, float *f, float *obs)
{
    const float *I = w->i, *V = w->vref, *sl = w->sl;
    float t1 = 60.0f / (fabsf(w->rpm) * DD_POLE_PAIRS);
    int n_per = (int)floorf((float)NF / (w->fs * t1)), m, s0, j, k, d, n = 0;
    float mi[3] = {0, 0, 0}, mv[3] = {0, 0, 0}, mabs[3] = {0, 0, 0}, vi[3] = {0, 0, 0}, vv[3] = {0, 0, 0};
    float irms[3], vrms[3], iref, vref, vdc = 0, idc = 0, zs = 0, crest = 0, inv_m;
    float m_imag = 0, m_vmag = 0, m_p = 0, q_imag = 0, q_vmag = 0, sd_imag = 0, sd_vmag = 0, sd_p = 0, zero[3] = {0, 0, 0}, thr;
    float ntc[3], cin, cout, rise[3], p_dev, tj_est, rmin, rmax, mean_end, mean_k2, mean_0, span;
    float res[3], pred[3], mmeas[3], exc[3], gain[3], d_end = 0, d_beg = 0, rms = 0, dT = 0, dTh = 0, pac, pdc, rnom;
    if (n_per < 1) n_per = 1;
    m = (int)rintf((float)n_per * t1 * w->fs); if (m > NF) m = NF;
    s0 = NF - m; inv_m = 1.0f / (float)m;

    for (j = s0; j < NF; j++) {
        for (k = 0; k < 3; k++) { mi[k] += I[3 * j + k]; mv[k] += V[3 * j + k]; mabs[k] += fabsf(I[3 * j + k]); }
        vdc += w->vdc[j]; idc += w->idc[j];
    }
    for (k = 0; k < 3; k++) { mi[k] *= inv_m; mv[k] *= inv_m; mabs[k] *= inv_m; }
    vdc *= inv_m; idc *= inv_m;
    for (j = s0; j < NF; j++) {
        float i0 = I[3 * j], i1 = I[3 * j + 1], i2 = I[3 * j + 2], v0 = V[3 * j], v1 = V[3 * j + 1], v2 = V[3 * j + 2];
        float ia = (2.0f * i0 - i1 - i2) / 3.0f, ib = (i1 - i2) / SQRT3, va = (2.0f * v0 - v1 - v2) / 3.0f, vb = (v1 - v2) / SQRT3;
        float im2 = ia * ia + ib * ib, vm2 = va * va + vb * vb, e;
        for (k = 0; k < 3; k++) {
            e = I[3 * j + k] - mi[k]; vi[k] += e * e; if (fabsf(e) > crest) crest = fabsf(e);
            e = V[3 * j + k] - mv[k]; vv[k] += e * e;
        }
        s_imag[j] = sqrtf(im2); s_vmag[j] = sqrtf(vm2); s_pow[j] = 1.5f * (va * ia + vb * ib);
        m_imag += s_imag[j]; m_vmag += s_vmag[j]; m_p += s_pow[j]; q_imag += im2; q_vmag += vm2;
        e = i0 + i1 + i2; zs += e * e;
    }
    m_imag *= inv_m; m_vmag *= inv_m; m_p *= inv_m; q_imag *= inv_m; q_vmag *= inv_m;
    for (k = 0; k < 3; k++) { irms[k] = sqrtf(vi[k] * inv_m); vrms[k] = sqrtf(vv[k] * inv_m); }
    iref = maxf((irms[0] + irms[1] + irms[2]) / 3.0f, 1e-3f); vref = maxf((vrms[0] + vrms[1] + vrms[2]) / 3.0f, 1e-3f);
    thr = 0.04f * SQRT2 * iref;
    for (j = s0; j < NF; j++) {
        float e;
        for (k = 0; k < 3; k++) if (fabsf(I[3 * j + k]) < thr) zero[k] += 1.0f;
        e = s_imag[j] - m_imag; sd_imag += e * e; e = s_vmag[j] - m_vmag; sd_vmag += e * e; e = s_pow[j] - m_p; sd_p += e * e;
    }
    sd_imag = sqrtf(sd_imag * inv_m); sd_vmag = sqrtf(sd_vmag * inv_m); sd_p = sqrtf(sd_p * inv_m);

    f[n++] = w->rpm; f[n++] = w->torque; f[n++] = vdc; f[n++] = iref;
    for (k = 0; k < 3; k++) f[n++] = irms[k] / iref;
    for (k = 0; k < 3; k++) f[n++] = mi[k] / iref;
    for (k = 0; k < 3; k++) f[n++] = mi[k] / maxf(mabs[k], 1e-3f);
    for (k = 0; k < 3; k++) f[n++] = zero[k] * inv_m;
    f[n++] = m_imag; f[n++] = sd_imag / maxf(m_imag, 1e-3f);
    f[n++] = sqrtf(zs * inv_m) / iref;
    f[n++] = crest / (SQRT2 * iref);
    for (k = 0; k < 3; k++) f[n++] = vrms[k] / vref;
    for (k = 0; k < 3; k++) f[n++] = mv[k] / vref;
    f[n++] = m_vmag / (vdc / SQRT3); f[n++] = sd_vmag / maxf(m_vmag, 1e-3f);
    f[n++] = m_p / 1e3f; f[n++] = sd_p / maxf(fabsf(m_p), 1.0f);
    f[n++] = m_p / maxf(1.5f * sqrtf(q_vmag * q_imag), 1e-3f);
    f[n++] = m_vmag / maxf(m_imag, 1e-3f);

    /* thermal quantities at the end of the slow window */
    for (k = 0; k < 3; k++) ntc[k] = sl[k * NS + NS - 1];
    cin = sl[3 * NS + NS - 1]; cout = sl[5 * NS + NS - 1];
    for (k = 0; k < 3; k++) rise[k] = ntc[k] - cin;
    p_dev = nominal_loss(SQRT2 * iref, vdc, w->fsw, (ntc[0] + ntc[1] + ntc[2]) / 3.0f + 273.15f, &tj_est);
    f[n++] = cin; f[n++] = 6.0f * p_dev;
    for (k = 0; k < 3; k++) f[n++] = rise[k];
    for (k = 0; k < 3; k++) f[n++] = rise[k] / maxf(p_dev, 1.0f);
    rmin = rmax = rise[0];
    for (k = 1; k < 3; k++) { if (rise[k] < rmin) rmin = rise[k]; if (rise[k] > rmax) rmax = rise[k]; }
    f[n++] = rmax - rmin;
    f[n++] = (rise[2] - rise[0]) / maxf(2.0f * p_dev, 1.0f); f[n++] = (rise[1] - rise[0]) / maxf(2.0f * p_dev, 1.0f);
    mean_end = (ntc[0] + ntc[1] + ntc[2]) / 3.0f;
    mean_k2 = (sl[NS - K2] + sl[NS + NS - K2] + sl[2 * NS + NS - K2]) / 3.0f;
    mean_0 = (sl[0] + sl[NS] + sl[2 * NS]) / 3.0f; span = 0.05f * (float)(NS - 1);
    f[n++] = (mean_end - mean_k2) / (0.05f * (float)(K2 - 1)); f[n++] = (mean_end - mean_0) / span;
    f[n++] = sl[4 * NS + NS - 1] - sl[4 * NS + NS - K2];
    { float s = 0; for (j = 0; j < NS; j++) s += sl[4 * NS + j]; f[n++] = s / (float)NS; }

    /* residuals of the nominal thermal observer */
    thermal_observer(sl, SQRT2 * iref, vdc, w->fsw, s_hat, s_fl);
    for (k = 0; k < 3; k++) {
        float sr = 0, sp = 0, sm = 0, mh = 0, mm = 0, spp = 0, spm = 0;
        for (j = NS - K2; j < NS; j++) { float me = sl[k * NS + j] - sl[3 * NS + j]; sr += me - s_hat[k * NS + j]; sp += s_hat[k * NS + j]; sm += me; }
        res[k] = sr / K2; pred[k] = maxf(sp / K2, 0.5f); mmeas[k] = sm / K2;
        for (j = 0; j < K2; j++) d_beg += sl[k * NS + j] - sl[3 * NS + j] - s_hat[k * NS + j];
        d_end += sr;
        for (j = 0; j < NS; j++) { mh += s_hat[k * NS + j]; mm += sl[k * NS + j] - sl[3 * NS + j]; }
        mh /= NS; mm /= NS;
        for (j = 0; j < NS; j++) { float pc = s_hat[k * NS + j] - mh; spp += pc * pc; spm += pc * (sl[k * NS + j] - sl[3 * NS + j] - mm); }
        exc[k] = sqrtf(spp / NS); gain[k] = exc[k] > 0.15f ? spm / spp : 1.0f;
    }
    for (j = 0; j < NS; j++) {
        float e = 0;
        for (k = 0; k < 3; k++) e += sl[k * NS + j] - sl[3 * NS + j] - s_hat[k * NS + j];
        e /= 3.0f; rms += e * e;
    }
    for (k = 0; k < 3; k++) f[n++] = res[k];
    for (k = 0; k < 3; k++) f[n++] = mmeas[k] / pred[k];
    f[n++] = (res[0] + res[1] + res[2]) / 3.0f;
    f[n++] = ((mmeas[0] + mmeas[1] + mmeas[2]) / 3.0f) / ((pred[0] + pred[1] + pred[2]) / 3.0f);
    f[n++] = (d_end - d_beg) / (3.0f * K2);
    f[n++] = sqrtf(rms / NS);
    for (k = 0; k < 3; k++) f[n++] = gain[k];
    f[n++] = (gain[0] + gain[1] + gain[2]) / 3.0f; f[n++] = (exc[0] + exc[1] + exc[2]) / 3.0f;

    /* tier E: battery current and coolant outlet temperature */
    pac = m_p / 1e3f; pdc = idc * vdc / 1e3f;
    f[n++] = idc; f[n++] = pdc; f[n++] = pdc - pac;
    f[n++] = cout - cin; f[n++] = (cout - cin) / maxf(6.0f * p_dev / 1e3f, 1e-2f);
    for (j = NS - K2; j < NS; j++) { dT += sl[5 * NS + j] - sl[3 * NS + j]; dTh += s_fl[j]; }
    dT /= K2; dTh = maxf(dTh / K2, 0.2f);
    f[n++] = dT - dTh; f[n++] = dT / dTh;

    /* tier S: on-state resistance of every switch from the on-state voltage samples */
    {
        float tj = tj_est;
        if (tj < DD_TJR[0]) tj = DD_TJR[0];
        if (tj > DD_TJR[6]) tj = DD_TJR[6];
        rnom = rds_nominal(tj, 0.9f * SQRT2 * iref);
    }
    for (d = 0; d < 6; d++) {
        int leg = d / 2, upper = (d % 2 == 0), even_on = ((w->par_low == 1) != upper), par = even_on ? 0 : 1;
        float sgn = upper ? 1.0f : -1.0f, svc = 0, scc = 0, rn = 1.0f, rr = 1.0f;
        int n_sel = 0, n_ok = 0, n_sat = 0, n_rev = 0;
        for (j = (par ^ w->k0_odd); j < NF; j += 2) {
            float cur = w->ictrl[3 * j + leg] * sgn, vd = w->vds[6 * j + d];
            int sat = fabsf(vd) > CFG_VDS_CLAMP - 0.5f;
            n_sel++; n_sat += sat; n_rev += (vd < -CFG_VDS_REV);
            if (!sat && fabsf(cur) > 15.0f) { svc += vd * cur; scc += cur * cur; n_ok++; }
        }
        if (n_ok > 8) { rn = svc / maxf(scc, 1e-6f) / rnom; rr = rn / w->rbase[leg]; }
        f[62 + 7 + d] = rn; f[62 + 7 + 6 + d] = rr;
        f[62 + 7 + 12 + d] = (float)n_sat / (float)n_sel; f[62 + 7 + 18 + d] = (float)n_rev / (float)n_sel;
    }
    if (obs) { memcpy(obs, s_hat, sizeof s_hat); memcpy(obs + 3 * NS, s_fl, sizeof s_fl); }
}

int diag_vds_flag(const diag_window_t *w)
{
    int d, j, flag = 0;
    for (d = 0; d < 6; d++) {
        int upper = (d % 2 == 0), even_on = ((w->par_low == 1) != upper), par = even_on ? 0 : 1;
        for (j = (par ^ w->k0_odd); j < NF; j += 2) {
            float vd = w->vds[6 * j + d];
            flag |= (vd < -CFG_VDS_REV) | (fabsf(vd) > CFG_VDS_CLAMP - 0.5f);
        }
    }
    return flag;
}

void diag_scale(const float *feat, float *fs, float *op)
{
    int k;
    for (k = 0; k < DIAG_NFEAT; k++) fs[k] = asinhf(0.5f * (feat[k] - NORM_FEAT_M[k]) * NORM_FEAT_IS[k]);
    op[0] = (feat[0] - NORM_OP_M[0]) * NORM_OP_IS[0]; op[1] = (feat[1] - NORM_OP_M[1]) * NORM_OP_IS[1];
}

static float rule_score(const float *fs, const uint8_t *col, const uint8_t *two, int n)
{
    float best = -1e30f; int k;
    for (k = 0; k < n; k++) {
        float z = fs[col[k]] - RULE_MU[col[k]];
        if (two[k]) z = fabsf(z);
        z *= RULE_ISD[col[k]];
        if (z > best) best = z;
    }
    return best;
}

int diag_rules(const float *fs)
{
    if (rule_score(fs, RULE_COL_GATE, RULE_ABS_GATE, RULE_N_GATE) > RULE_TH_GATE) return 1;
    if (rule_score(fs, RULE_COL_RDS, RULE_ABS_RDS, RULE_N_RDS) > RULE_TH_RDS) return 2;
    if (rule_score(fs, RULE_COL_COOL, RULE_ABS_COOL, RULE_N_COOL) > RULE_TH_COOL) return 3;
    return 0;
}

static int softmax4(const float *z, float *p)
{
    float mx = z[0], s = 0; int k, best = 0;
    for (k = 1; k < 4; k++) if (z[k] > mx) { mx = z[k]; best = k; }
    for (k = 0; k < 4; k++) { p[k] = expf(z[k] - mx); s += p[k]; }
    for (k = 0; k < 4; k++) p[k] /= s;
    return best;
}

int diag_trees(const float *fs, float *proba)
{
    float m[XGB_NCLASS]; int t;
    for (t = 0; t < XGB_NCLASS; t++) m[t] = XGB_BASE[t];
    for (t = 0; t < XGB_NTREE; t++) {
        unsigned o = XGB_OFF[t], nd = o;
        while (XGB_FEAT[nd] >= 0) nd = o + (fs[XGB_FEAT[nd]] < XGB_THR[nd] ? XGB_YES[nd] : XGB_NO[nd]);
        m[t % XGB_NCLASS] += XGB_THR[nd];
    }
    return softmax4(m, proba);
}

/* ------------------------------------------------------------------ network */
static int out_len(int lin, int k, int stride, int dil) { return (lin + 2 * dil * (k / 2) - dil * (k - 1) - 1) / stride + 1; }

/* conv1d + ReLU, x (cin, lin) -> y (cout, lout); y == NULL: only the mean over time is returned in mean */
static void conv_f(const float *x, int cin, int lin, const float *wt, const float *b, int cout, int k, int stride, int dil, float *y, float *mean)
{
    int lout = out_len(lin, k, stride, dil), co, t, ci, j, pad = dil * (k / 2);
    for (co = 0; co < cout; co++) {
        const float *wc = wt + co * cin * k; float sum = 0.0f;
        for (t = 0; t < lout; t++) {
            int base = t * stride - pad, j0 = 0, j1 = k; float acc = b[co];
            while (base + j0 * dil < 0) j0++;
            while (base + (j1 - 1) * dil >= lin) j1--;
            for (ci = 0; ci < cin; ci++) {
                const float *xr = x + ci * lin + base, *wr = wc + ci * k;
                for (j = j0; j < j1; j++) acc += wr[j] * xr[j * dil];
            }
            if (acc < 0.0f) acc = 0.0f;
            if (y) y[co * lout + t] = acc; else sum += acc;
        }
        if (!y) mean[co] = sum / (float)lout;
    }
}

/* fixed-point version: int8 weights, int16 activations, int32 accumulator; requantisation by a Q30 multiplier */
static void conv_q(const int16_t *x, int cin, int lin, const int8_t *wt, const int32_t *b, int cout, int k, int stride, int dil,
                   const int32_t *mult, const float *oscale, int16_t *y, float *mean)
{
    int lout = out_len(lin, k, stride, dil), co, t, ci, j, pad = dil * (k / 2);
    for (co = 0; co < cout; co++) {
        const int8_t *wc = wt + co * cin * k; int64_t sum = 0;
        for (t = 0; t < lout; t++) {
            int base = t * stride - pad, j0 = 0, j1 = k; int32_t acc = b[co];
            while (base + j0 * dil < 0) j0++;
            while (base + (j1 - 1) * dil >= lin) j1--;
            for (ci = 0; ci < cin; ci++) {
                const int16_t *xr = x + ci * lin + base; const int8_t *wr = wc + ci * k;
                for (j = j0; j < j1; j++) acc += (int32_t)wr[j] * (int32_t)xr[j * dil];
            }
            if (acc < 0) acc = 0;
            if (y) {
                int64_t v = ((int64_t)acc * mult[co] + ((int64_t)1 << (Q_SHIFT - 1))) >> Q_SHIFT;
                y[co * lout + t] = (int16_t)(v > 32767 ? 32767 : v);
            } else sum += acc;
        }
        if (!y) mean[co] = (float)sum * oscale[co] / (float)lout;
    }
}

static void dense(const float *x, int nin, const float *wt, const float *b, int nout, float *y, int relu)
{
    int o, i;
    for (o = 0; o < nout; o++) {
        float acc = b[o]; const float *wr = wt + o * nin;
        for (i = 0; i < nin; i++) acc += wr[i] * x[i];
        y[o] = (relu && acc < 0.0f) ? 0.0f : acc;
    }
}

static int16_t sat16(float v)
{
    v = rintf(v);
    return (int16_t)(v > 32767.0f ? 32767.0f : (v < -32767.0f ? -32767.0f : v));
}

/* network inputs of tier S (py/fm.py make_inputs), scaled with the training statistics.
 * fast (14, NF): i a b c, vref a b c, vdc, idc, six on-state voltages (clamped samples blanked)
 * slow (10, NS): NTC rise A B C, coolant inlet, torque command, observer residual A B C, coolant rise, its residual */
static float fast_in(const diag_window_t *w, int c, int j)
{
    float v;
    if (c < 3) v = w->i[3 * j + c];
    else if (c < 6) v = w->vref[3 * j + c - 3];
    else if (c == 6) v = w->vdc[j];
    else if (c == 7) v = w->idc[j];
    else { v = w->vds[6 * j + c - 8]; if (fabsf(v) > 3.5f) v = 0.0f; }
    return (v - NORM_FAST_M[c]) * NORM_FAST_IS[c];
}

static float slow_in(const diag_window_t *w, const float *obs, int c, int j)
{
    const float *sl = w->sl; float cin = sl[3 * NS + j], v;
    if (c < 3) v = sl[c * NS + j] - cin;
    else if (c == 3) v = cin;
    else if (c == 4) v = sl[4 * NS + j];
    else if (c < 8) v = sl[(c - 5) * NS + j] - cin - obs[(c - 5) * NS + j];
    else if (c == 8) v = sl[5 * NS + j] - cin;
    else v = sl[5 * NS + j] - cin - obs[3 * NS + j];
    return (v - NORM_SLOW_M[c]) * NORM_SLOW_IS[c];
}

int diag_fmanet(const diag_window_t *w, const float *obs, const float *fs, const float *op, int fixed, float *logits)
{
    static float me[96], mt[64], ze[48], zt[48], zp[48], h[96], o[32], g[48], fu[240], h1[240], h2[64];
    float p[4]; int c, j;
    if (!fixed) {
        for (c = 0; c < DIAG_CFAST; c++) for (j = 0; j < NF; j++) bufB.f[c * NF + j] = fast_in(w, c, j);
        conv_f(bufB.f, DIAG_CFAST, NF, W_ec1, B_ec1, 32, 9, 1, 1, bufA.f, 0);
        conv_f(bufA.f, 32, NF, W_ec2, B_ec2, 64, 7, 2, 1, bufB.f, 0);
        conv_f(bufB.f, 64, out_len(NF, 7, 2, 1), W_ec3, B_ec3, 96, 5, 2, 1, 0, me);
        for (c = 0; c < DIAG_CSLOW; c++) for (j = 0; j < NS; j++) bufB.f[c * NS + j] = slow_in(w, obs, c, j);
        conv_f(bufB.f, DIAG_CSLOW, NS, W_tc1, B_tc1, 24, 11, 1, 1, bufA.f, 0);
        conv_f(bufA.f, 24, NS, W_tc2, B_tc2, 48, 7, 1, 2, bufB.f, 0);
        conv_f(bufB.f, 48, NS, W_tc3, B_tc3, 64, 5, 1, 4, 0, mt);
    } else {
        for (c = 0; c < DIAG_CFAST; c++) for (j = 0; j < NF; j++) bufB.q[c * NF + j] = sat16(fast_in(w, c, j) * Q_e_INV_SIN);
        conv_q(bufB.q, DIAG_CFAST, NF, QW_ec1, QB_ec1, 32, 9, 1, 1, QM_ec1, 0, bufA.q, 0);
        conv_q(bufA.q, 32, NF, QW_ec2, QB_ec2, 64, 7, 2, 1, QM_ec2, 0, bufB.q, 0);
        conv_q(bufB.q, 64, out_len(NF, 7, 2, 1), QW_ec3, QB_ec3, 96, 5, 2, 1, 0, QS_ec3, 0, me);
        for (c = 0; c < DIAG_CSLOW; c++) for (j = 0; j < NS; j++) bufB.q[c * NS + j] = sat16(slow_in(w, obs, c, j) * Q_t_INV_SIN);
        conv_q(bufB.q, DIAG_CSLOW, NS, QW_tc1, QB_tc1, 24, 11, 1, 1, QM_tc1, 0, bufA.q, 0);
        conv_q(bufA.q, 24, NS, QW_tc2, QB_tc2, 48, 7, 1, 2, QM_tc2, 0, bufB.q, 0);
        conv_q(bufB.q, 48, NS, QW_tc3, QB_tc3, 64, 5, 1, 4, 0, QS_tc3, 0, mt);
    }
    dense(me, 96, W_efc, B_efc, 48, ze, 1);
    dense(mt, 64, W_tfc, B_tfc, 48, zt, 1);
    dense(fs, DIAG_NFEAT, W_p1, B_p1, 96, h, 1); dense(h, 96, W_p2, B_p2, 48, zp, 1);
    dense(op, 2, W_op, B_op, 32, o, 1);
    dense(o, 32, W_ge, B_ge, 48, g, 0); for (j = 0; j < 48; j++) ze[j] *= 1.0f / (1.0f + expf(-g[j]));
    dense(o, 32, W_gt, B_gt, 48, g, 0); for (j = 0; j < 48; j++) zt[j] *= 1.0f / (1.0f + expf(-g[j]));
    dense(o, 32, W_gp, B_gp, 48, g, 0); for (j = 0; j < 48; j++) zp[j] *= 1.0f / (1.0f + expf(-g[j]));
    for (j = 0; j < 48; j++) { fu[j] = ze[j]; fu[48 + j] = zt[j]; fu[96 + j] = zp[j]; fu[144 + j] = ze[j] * zp[j]; fu[192 + j] = zt[j] * zp[j]; }
    dense(fu, 240, W_h1, B_h1, 240, h1, 1); dense(h1, 240, W_h2, B_h2, 64, h2, 1); dense(h2, 64, W_h3, B_h3, 4, logits, 0);
    return softmax4(logits, p);
}
