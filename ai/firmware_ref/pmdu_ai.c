/* pmdu_ai.c — see pmdu_ai.h. Mirrors pmdu/features.py, pmdu/detectors.py and the TFLite int8 kernels. */
#include "pmdu_ai.h"
#include "pmdu_model_data.h"
#include <math.h>
#include <stddef.h>

/* ------------------------------------------------------------------ helpers */
static float mean_f(const float *x, int n) { double s = 0; for (int i = 0; i < n; i++) s += x[i]; return (float)(s / n); }
static float std_f(const float *x, int n, float m) {
    double s = 0; for (int i = 0; i < n; i++) { double d = x[i] - m; s += d * d; } return (float)sqrt(s / n);
}
static float min_f(const float *x, int n) { float m = x[0]; for (int i = 1; i < n; i++) if (x[i] < m) m = x[i]; return m; }
static float max_f(const float *x, int n) { float m = x[0]; for (int i = 1; i < n; i++) if (x[i] > m) m = x[i]; return m; }
static float hf_f(const float *x, int n) {   /* RMS of the first difference */
    double s = 0; for (int i = 1; i < n; i++) { double d = x[i] - x[i - 1]; s += d * d; } return (float)sqrt(s / (n - 1));
}
static float lfo_f(const float *x) {         /* std of ten 10 ms block means */
    float b[PMDU_WIN / 50]; const int nb = PMDU_WIN / 50;
    for (int k = 0; k < nb; k++) b[k] = mean_f(x + 50 * k, 50);
    return std_f(b, nb, mean_f(b, nb));
}
static float p15_mean(const float *c) {      /* window mean of cmd^1.5 */
    double s = 0; for (int i = 0; i < PMDU_CMD_PER_WIN; i++) { double v = c[i] > 0 ? c[i] : 0; s += v * sqrt(v); }
    return (float)(s / PMDU_CMD_PER_WIN);
}

void pmdu_feat_init(pmdu_feat_state_t *st) {
    st->have_prev = 0; st->r_e = 0.f; st->r_ref = 0.f; st->r_ref_set = 0; st->n_armed = 0;
    st->prev_vm = st->prev_im = st->prev_pa = st->prev_pb = st->prev_pp = 0.f;
}

/* ------------------------------------------------------------------ features (order = FEATURE_NAMES) */
void pmdu_features(const pmdu_window_t *w, pmdu_feat_state_t *st, float f[PMDU_N_FEAT]) {
    const int N = PMDU_WIN;
    const float nc = (float)w->n_cells;
    float vm = mean_f(w->v_pack, N), im = mean_f(w->i_pack, N);
    float cm = mean_f(w->cmd_mean, PMDU_CMD_PER_WIN);
    int armed = cm > 0.01f;

    /* internal resistance from window-to-window current steps (EMA) and the pack's own reference */
    if (st->have_prev) {
        float di = im - st->prev_im;
        if (fabsf(di) > PMDU_DI_MIN) {
            float ri = -(vm - st->prev_vm) / di;
            if (ri < 0.f) ri = 0.f;
            if (ri > 0.5f) ri = 0.5f;
            st->r_e = (st->r_e == 0.f) ? ri : (1.f - PMDU_R_ALPHA) * st->r_e + PMDU_R_ALPHA * ri;
        }
    }
    st->n_armed += armed;
    if (!st->r_ref_set && st->n_armed >= PMDU_R_REF_WIN) { st->r_ref = st->r_e; st->r_ref_set = 1; }
    float rd = st->r_ref_set ? st->r_e - st->r_ref : 0.f;

    int dips = 0; float lim = vm * (1.f - PMDU_DIP_FRAC);
    for (int i = 0; i < N; i++) dips += w->v_pack[i] < lim;

    float am = mean_f(w->i_esc_a, N), bm = mean_f(w->i_esc_b, N);
    float pa = p15_mean(w->cmd_a), pb = p15_mean(w->cmd_b), pp = mean_f(w->cmd_p15, PMDU_CMD_PER_WIN);
    float pa_e = pa, pb_e = pb, pp_e = pp;
    if (st->have_prev) {
        pa_e = PMDU_LAG_MIX * pa + (1.f - PMDU_LAG_MIX) * st->prev_pa;
        pb_e = PMDU_LAG_MIX * pb + (1.f - PMDU_LAG_MIX) * st->prev_pb;
        pp_e = PMDU_LAG_MIX * pp + (1.f - PMDU_LAG_MIX) * st->prev_pp;
    }
    float vs = vm > 1.f ? vm : 1.f;
    float vfc = mean_f(w->v_fc, N);
    double pc = 0; for (int i = 0; i < N; i++) pc += (double)w->i_cam[i] * w->v_cam[i];

    f[0] = vm / nc;
    f[1] = min_f(w->v_pack, N) / nc;
    f[2] = im;
    f[3] = std_f(w->i_pack, N, im);
    f[4] = st->r_e * 1000.f;
    f[5] = (vm + im * st->r_e) / nc;
    f[6] = (float)dips;
    f[7] = am; f[8] = bm;
    f[9] = std_f(w->i_esc_a, N, am); f[10] = std_f(w->i_esc_b, N, bm);
    f[11] = hf_f(w->i_esc_a, N); f[12] = hf_f(w->i_esc_b, N);
    f[13] = lfo_f(w->i_esc_a); f[14] = lfo_f(w->i_esc_b);
    f[15] = (am - bm) / (am + bm + 1.f);
    f[16] = am - PMDU_K_ESC * pa_e / vs;
    f[17] = bm - PMDU_K_ESC * pb_e / vs;
    f[18] = mean_f(w->cmd_a, PMDU_CMD_PER_WIN);
    f[19] = mean_f(w->cmd_b, PMDU_CMD_PER_WIN);
    f[20] = cm;
    f[21] = mean_f(w->i_fc, N);
    f[22] = vfc; f[23] = std_f(w->v_fc, N, vfc);
    f[24] = mean_f(w->i_tel, N); f[25] = max_f(w->i_tel, N);
    f[26] = mean_f(w->i_cam, N);
    f[27] = mean_f(w->v_cam, N) - w->cam_setpoint;
    f[28] = mean_f(w->t_board, N);
    f[29] = im - (PMDU_K_PACK * pp_e + PMDU_K_AV) / vs;
    f[30] = (float)(pc / N);
    f[31] = rd * 1000.f;

    st->prev_vm = vm; st->prev_im = im; st->prev_pa = pa; st->prev_pb = pb; st->prev_pp = pp; st->have_prev = 1;
}

/* ------------------------------------------------------------------ physics rules */
static float rules_eval(const float f[PMDU_N_FEAT], int *esc_branch, int *top_rule) {
    float worst = -1e30f, sa = -1e30f, sb = -1e30f;
    int top = 0;
    for (int k = 0; k < PMDU_N_RULES; k++) {
        float v;
        switch (RULE_KIND[k]) {
            case 1:  v = f[RULE_I[k]] - f[RULE_J[k]]; break;            /* difference */
            case 2:  v = f[RULE_I[k]] / (f[RULE_J[k]] + 1.f); break;     /* ratio */
            default: v = f[RULE_I[k]];
        }
        float z = (v - RULE_MED[k]) / RULE_MAD[k];
        if (RULE_ABS[k]) z = fabsf(z);
        z /= RULE_TAU[k];
        if (z > worst) { worst = z; top = k; }
        if (k == PMDU_RULE_ESC_A_RES || k == PMDU_RULE_ESC_A_OSC) { if (z > sa) sa = z; }
        if (k == PMDU_RULE_ESC_B_RES || k == PMDU_RULE_ESC_B_OSC) { if (z > sb) sb = z; }
    }
    if (esc_branch) *esc_branch = sa >= sb ? 0 : 1;   /* which ESC branch the rules blame */
    if (top_rule) *top_rule = top;
    return worst;
}

float pmdu_rules_score(const float f[PMDU_N_FEAT], int *esc_branch) {
    return rules_eval(f, esc_branch, NULL);
}

/* ------------------------------------------------------------------ TFLite-compatible int8 arithmetic */
static int32_t srdhm(int32_t a, int32_t b) {          /* SaturatingRoundingDoublingHighMul */
    if (a == b && a == INT32_MIN) return INT32_MAX;
    int64_t ab = (int64_t)a * (int64_t)b;
    int32_t nudge = ab >= 0 ? (1 << 30) : (1 - (1 << 30));
    return (int32_t)((ab + nudge) / (1ll << 31));
}
static int32_t rdbpot(int32_t x, int e) {             /* RoundingDivideByPOT */
    int32_t mask = (int32_t)((1ll << e) - 1), rem = x & mask, thr = (mask >> 1) + (x < 0 ? 1 : 0);
    return (x >> e) + (rem > thr ? 1 : 0);
}
static int32_t mbqm(int32_t x, int32_t m, int shift) {
    int ls = shift > 0 ? shift : 0, rs = shift > 0 ? 0 : -shift;
    return rdbpot(srdhm(x * (1 << ls), m), rs);
}

static void dense_q(const int8_t *in, int n_in, int8_t *out, int n_out, const int8_t *W, const int32_t *B,
                    const int32_t *mult, const int8_t *shift, int32_t in_zp, int32_t out_zp, int32_t lo, int32_t hi) {
    for (int o = 0; o < n_out; o++) {
        int32_t acc = B[o];
        const int8_t *w = W + o * n_in;
        for (int i = 0; i < n_in; i++) acc += (int32_t)w[i] * ((int32_t)in[i] - in_zp);
        acc = mbqm(acc, mult[o], shift[o]) + out_zp;
        if (acc < lo) acc = lo;
        if (acc > hi) acc = hi;
        out[o] = (int8_t)acc;
    }
}

float pmdu_ae_score(const float f[PMDU_N_FEAT], int *top_group) {
    float z[PMDU_N_FEAT];
    int8_t x[PMDU_N_FEAT], h1[AE_H1], h2[AE_H2], h3[AE_H1], y[PMDU_N_FEAT];
    for (int i = 0; i < PMDU_N_FEAT; i++) {
        z[i] = (f[i] - FEAT_MU[i]) / FEAT_SD[i];
        if (z[i] > PMDU_Z_CLIP) z[i] = PMDU_Z_CLIP;
        if (z[i] < -PMDU_Z_CLIP) z[i] = -PMDU_Z_CLIP;
        float q = roundf(z[i] / AE_IN_SCALE) + AE_IN_ZP;
        x[i] = (int8_t)(q < -128 ? -128 : (q > 127 ? 127 : q));
    }
    dense_q(x, PMDU_N_FEAT, h1, AE_H1, AE_W0, AE_B0, AE_M0, AE_S0, AE_ZP_IN0, AE_ZP_OUT0, AE_LO0, 127);
    dense_q(h1, AE_H1, h2, AE_H2, AE_W1, AE_B1, AE_M1, AE_S1, AE_ZP_IN1, AE_ZP_OUT1, AE_LO1, 127);
    dense_q(h2, AE_H2, h3, AE_H1, AE_W2, AE_B2, AE_M2, AE_S2, AE_ZP_IN2, AE_ZP_OUT2, AE_LO2, 127);
    dense_q(h3, AE_H1, y, PMDU_N_FEAT, AE_W3, AE_B3, AE_M3, AE_S3, AE_ZP_IN3, AE_ZP_OUT3, AE_LO3, 127);
    float err = 0.f, gerr[PMDU_N_GROUPS] = {0}; int gcnt[PMDU_N_GROUPS] = {0};
    for (int i = 0; i < PMDU_N_FEAT; i++) {
        float r = ((float)y[i] - AE_OUT_ZP) * AE_OUT_SCALE;
        float e = (z[i] - r) * (z[i] - r);
        err += e;
        int g = FEAT_GROUP[i];
        if (g >= 0) { gerr[g] += e; gcnt[g]++; }
    }
    if (top_group) {
        int best = 0; float bv = -1.f;
        for (int g = 0; g < PMDU_N_GROUPS; g++) { float v = gcnt[g] ? gerr[g] / gcnt[g] : 0.f; if (v > bv) { bv = v; best = g; } }
        *top_group = best;
    }
    return err / PMDU_N_FEAT;
}

const char *pmdu_group_name(int g) {
    return (g >= 0 && g < PMDU_N_GROUPS) ? PMDU_GROUP_NAMES_DATA[g] : "?";
}

/* ------------------------------------------------------------------ alarm logic */
void pmdu_alarm_init(pmdu_alarm_state_t *a) { a->n_seen = 0; a->run = 0; }

static float smooth_push(float *ring, int n_seen, float v) {
    /* causal moving average over PMDU_SMOOTH windows; first windows pass through (as in Python) */
    ring[n_seen % PMDU_SMOOTH] = v;
    if (n_seen < PMDU_SMOOTH - 1) return v;
    float s = 0; for (int k = 0; k < PMDU_SMOOTH; k++) s += ring[k]; return s / PMDU_SMOOTH;
}

void pmdu_step(const pmdu_window_t *w, pmdu_feat_state_t *fs, pmdu_alarm_state_t *as, pmdu_result_t *r) {
    pmdu_features(w, fs, r->feat);
    r->armed = r->feat[20] > 0.01f;
    int br = 0, top_rule = 0;
    float rs = rules_eval(r->feat, &br, &top_rule);
    float ae = pmdu_ae_score(r->feat, &r->top_group);
    /* the AE finds "ESC" reliably but not which branch; the branch comes from the rules */
    if (r->top_group == PMDU_GROUP_ESC_A || r->top_group == PMDU_GROUP_ESC_B || r->top_group == PMDU_GROUP_ESC_BAL)
        r->top_group = br == 0 ? PMDU_GROUP_ESC_A : PMDU_GROUP_ESC_B;
    float rs_s = smooth_push(as->ring_rules, as->n_seen, rs);
    float ae_s = smooth_push(as->ring_ae, as->n_seen, ae);
    as->n_seen++;
    r->rules_score = rs_s;
    r->ae_score = ae_s;
    r->hybrid_score = rs_s > ae_s / TAU_AE ? rs_s : ae_s / TAU_AE;
    /* explanation: the term that drives the hybrid score explains it */
    if (rs_s >= ae_s / TAU_AE) {
        int g = RULE_GROUP[top_rule];
        r->top_group = g >= 0 ? g : (br == 0 ? PMDU_GROUP_ESC_A : PMDU_GROUP_ESC_B);
    }
    as->run = r->hybrid_score > TAU_HYBRID ? as->run + 1 : 0;
    r->alarm = as->run >= PMDU_PERSIST;
}
