/* Timing code for the four versions of the gated recurrent network.
 * It reuses the matrix routines of ../cpu/kern.c, so every version calls the same code.
 * Build:  vector  gcc -O3 -march=native -ffp-contract=off -fPIC -shared gru_kern.c -o libgru_vec.so -lmvec -lm
 *         scalar  gcc -O2 -funroll-loops -fno-tree-vectorize -fno-tree-slp-vectorize -ffp-contract=off -DSCALAR \
 *                 -fPIC -shared gru_kern.c -o libgru_sc.so -lm
 */
#include "../cpu/kern.c"

enum { G_FLOAT = 0, G_ANN = 1, G_DELTA = 2, G_SNN = 3 };

typedef struct {
    double bytes;        /* weight bytes read */
    double ops;          /* multiply-accumulates (dense) or event additions asked for */
    double mac_done;     /* weight-times-value operations actually carried out, padding included */
    double ev_x, ev_h;   /* delta: changed values */
    double sops;         /* spiking: synaptic operations */
    double nll;          /* summed negative log likelihood, natural log */
    double chars;
} GCount;

/* add val[e] times weight column idx[e] to acc, for every event e */
static void ev_graded(const Op *p, const int32_t *idx, const int32_t *val, int m, int32_t *acc) {
    const int np = p->np;
#ifndef SCALAR
    int o0 = 0;
#define GR(R)                                                                              \
    do {                                                                                   \
        __m512i t[R];                                                                      \
        for (int r = 0; r < R; r++) t[r] = _mm512_loadu_si512(acc + o0 + 16 * r);          \
        for (int e = 0; e < m; e++) {                                                      \
            /* low half of each lane holds the value, high half zero: one madd per lane */  \
            __m512i xv = _mm512_set1_epi32(val[e] & 0xffff);                               \
            const int8_t *w = p->col + (size_t)idx[e] * np + o0;                           \
            for (int r = 0; r < R; r++)                                                    \
                t[r] = _mm512_dpwssd_epi32(t[r], _mm512_cvtepi8_epi32(                     \
                    _mm_loadu_si128((const __m128i *)(w + 16 * r))), xv);                  \
        }                                                                                  \
        for (int r = 0; r < R; r++) _mm512_storeu_si512(acc + o0 + 16 * r, t[r]);          \
    } while (0)
    while (np - o0 >= 128) { GR(8); o0 += 128; }
    switch ((np - o0) / 16) {
    case 7: GR(7); break;
    case 6: GR(6); break;
    case 5: GR(5); break;
    case 4: GR(4); break;
    case 3: GR(3); break;
    case 2: GR(2); break;
    case 1: GR(1); break;
    }
#else
    for (int e = 0; e < m; e++) add_col_mul(acc, p->col + (size_t)idx[e] * np, np, val[e]);
#endif
}

/* indices and values of the non-zero entries */
static int list_nz(const uint8_t *x, int n, int sgn, int32_t *idx, int32_t *val) {
    int m = events(x, n, idx);
    for (int e = 0; e < m; e++) val[e] = sgn ? (int8_t)x[idx[e]] : x[idx[e]];
    return m;
}

/* values that differ from the held ones by more than thr (integer steps): list them, hold them */
static int list_changes(const int8_t *now_, int8_t *held, int n, int thr, int32_t *idx, int32_t *val) {
    int m = 0;
#ifndef SCALAR
    __m512i t = _mm512_set1_epi16((short)thr);
    __m512i base = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    for (int i = 0; i < n; i += 32) {
        __mmask32 in = n - i >= 32 ? 0xffffffffu : (1u << (n - i)) - 1;
        __m256i a8 = _mm256_loadu_si256((const __m256i *)(now_ + i));
        __m256i b8 = _mm256_loadu_si256((const __m256i *)(held + i));
        __m512i d = _mm512_sub_epi16(_mm512_cvtepi8_epi16(a8), _mm512_cvtepi8_epi16(b8));
        __mmask32 k = _mm512_mask_cmpgt_epi16_mask(in, _mm512_abs_epi16(d), t);
        if (!k) continue;
        _mm256_mask_storeu_epi8(held + i, k, a8);
        __m512i lo = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(d));
        __m512i hi = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(d, 1));
        __mmask16 kl = (__mmask16)k, kh = (__mmask16)(k >> 16);
        _mm512_mask_compressstoreu_epi32(idx + m, kl, _mm512_add_epi32(base, _mm512_set1_epi32(i)));
        _mm512_mask_compressstoreu_epi32(val + m, kl, lo);
        m += __builtin_popcount(kl);
        _mm512_mask_compressstoreu_epi32(idx + m, kh, _mm512_add_epi32(base, _mm512_set1_epi32(i + 16)));
        _mm512_mask_compressstoreu_epi32(val + m, kh, hi);
        m += __builtin_popcount(kh);
    }
#else
    for (int i = 0; i < n; i++) {
        int d = now_[i] - held[i];
        if (d > thr || d < -thr) {
            idx[m] = i;
            val[m] = d;
            m++;
            held[i] = now_[i];
        }
    }
#endif
    return m;
}

static void tanh_quant(const float *h, int8_t *q, int n) { quant_s8(h, (uint8_t *)q, n); }

static void gates(const float *a, const float *b, float *h, int H) {
    static float R[BUF] AL, Zg[BUF] AL, N[BUF] AL, S[BUF] AL;
    for (int i = 0; i < H; i++) S[i] = a[i] + b[i];
    vsig(S, R, H);
    for (int i = 0; i < H; i++) S[i] = a[H + i] + b[H + i];
    vsig(S, Zg, H);
    for (int i = 0; i < H; i++) S[i] = a[2 * H + i] + R[i] * b[2 * H + i];
    vtanh(S, N, H);
    for (int i = 0; i < H; i++) h[i] = (1.f - Zg[i]) * N[i] + Zg[i] * h[i];
}

static void count_dense(GCount *c, const Op *p) {
    c->bytes += (double)p->np * p->ng * 4;
    c->mac_done += (double)p->np * p->ng * 4;
}

/* one matrix on 8-bit values with the chosen routine, result in acc (fresh) */
static void apply(const Op *p, const uint8_t *x, int kern, int kind, int32_t *acc, GCount *c) {
    static int32_t IX[BUF] AL, VL[BUF] AL;
    if (kern == EVENT && kind != BIN) {
        memset(acc, 0, p->np * sizeof *acc);
        int m = list_nz(x, p->nin, kind == S8, IX, VL);
        ev_graded(p, IX, VL, m, acc);
        if (c) { c->bytes += (double)m * p->np; c->mac_done += (double)m * p->np; }
        return;
    }
    matvec(p, x, acc, kern, kind);
    if (!c) return;
    int nz = 0, groups = 0;
    for (int j = 0; j < p->nin; j++) nz += x[j] != 0;
    for (int g = 0; g < p->ng; g++) {
        int any = 0;
        for (int j = 4 * g; j < 4 * g + 4 && j < p->nin; j++) any |= x[j];
        groups += any != 0;
    }
    if (kern == EVENT) { c->bytes += (double)nz * p->np; c->mac_done += (double)nz * p->np; }
    else if (kern == SKIP) { c->bytes += (double)groups * 4 * p->np; c->mac_done += (double)groups * 4 * p->np; }
    else count_dense(c, p);
}

static double nll(const float *y, int V, int target) {
    float mx = y[0];
    for (int i = 1; i < V; i++) if (y[i] > mx) mx = y[i];
    double s = 0;
    for (int i = 0; i < V; i++) s += exp((double)(y[i] - mx));
    return log(s) - (y[target] - mx);
}

/* op[0]: input weights (3H x E), op[1]: recurrent (3H x H), op[2]: output (V x H).
 * emb_i: V x 64 bytes, 8-bit signed values (ann, delta) or 0/1 spikes (snn); emb_f: V x 64 floats.
 * text: n characters; target of text[t] is text[t+1]. State is reset every `window` characters.
 * thr: delta threshold in 8-bit steps. T: spiking timesteps. gain: spiking output scale.
 * th: spiking thresholds (H). kern: routine for op[0], op[1], op[2].
 * returns nanoseconds for all n characters */
double gru_run(const Op *op, int mode, int n, int window, const int32_t *text, const int8_t *emb_i,
               const float *emb_f, const float *bi, const float *bh, const float *bo, const float *th,
               float gain, int T, int thr, const int *kern, int32_t *pred, GCount *cnt) {
    static float A0[BUF] AL, A[BUF] AL, B[BUF] AL, Hs[BUF] AL, Y[BUF] AL, FH[BUF] AL, FX[BUF] AL;
    static int32_t ACI[BUF] AL, ACH[BUF] AL, ACO[BUF] AL, IX[BUF] AL, VL[BUF] AL, NS[BUF] AL;
    static uint8_t XB[128] AL, MSG[BUF] AL, CNT8[BUF] AL;
    static int8_t HX[128] AL, HH[BUF] AL, Q[BUF] AL;
    const int H = op[1].nin, E = op[0].nin, V = op[2].nout;
    const int npi = op[0].np, nph = op[1].np, npo = op[2].np;
    const int Hp = (H + 63) / 64 * 64;
    double t0 = now();
    for (int s = 0; s < n; s++) {
        if (s % window == 0) {
            memset(Hs, 0, Hp * sizeof(float));
            memset(MSG, 0, Hp + 64);
            memset(Q, 0, Hp + 64);
            memset(HX, 0, sizeof HX);
            memset(HH, 0, Hp + 64);
            memset(ACI, 0, npi * sizeof *ACI);
            memset(ACH, 0, nph * sizeof *ACH);
            memset(ACO, 0, npo * sizeof *ACO);
            memset(FH, 0, (Hp + 64) * sizeof(float));
        }
        const int ch = text[s];
        if (mode == G_FLOAT) {
            memcpy(FX, emb_f + (size_t)ch * E, E * sizeof(float));
            matvec_f(&op[0], FX, A);
            matvec_f(&op[1], FH, B);
            addf(A, bi, npi);
            addf(B, bh, nph);
            gates(A, B, Hs, H);
            memcpy(FH, Hs, H * sizeof(float));
            matvec_f(&op[2], FH, Y);
            addf(Y, bo, npo);
            if (cnt) { cnt->bytes += 4.0 * ((double)E * npi + (double)H * nph + (double)H * npo); }
        } else if (mode == G_ANN) {
            memcpy(XB, emb_i + (size_t)ch * E, E);
            apply(&op[0], XB, kern[0], S8, ACI, cnt);
            to_real(&op[0], ACI, A, 1.f / 127.f);
            apply(&op[1], MSG, kern[1], S8, ACH, cnt);
            to_real(&op[1], ACH, B, 1.f / 127.f);
            addf(A, bi, npi);
            addf(B, bh, nph);
            gates(A, B, Hs, H);
            tanh_quant(Hs, (int8_t *)MSG, H);
            memset(MSG + H, 0, 64);
            apply(&op[2], MSG, kern[2], S8, ACO, cnt);
            to_real(&op[2], ACO, Y, 1.f / 127.f);
            addf(Y, bo, npo);
            if (cnt) cnt->ops += (double)E * 3 * H + (double)H * 3 * H + (double)H * V;
        } else if (mode == G_DELTA) {
            /* input vector: pass on changes */
            int mx = list_changes(emb_i + (size_t)ch * E, HX, E, thr, IX, VL);
            if (kern[0] == EVENT) {
                ev_graded(&op[0], IX, VL, mx, ACI);
                if (cnt) { cnt->bytes += (double)mx * npi; cnt->mac_done += (double)mx * npi; }
            } else apply(&op[0], (const uint8_t *)HX, DENSE, S8, ACI, cnt);
            to_real(&op[0], ACI, A, 1.f / 127.f);
            if (kern[1] != EVENT) apply(&op[1], (const uint8_t *)HH, DENSE, S8, ACH, cnt);
            to_real(&op[1], ACH, B, 1.f / 127.f);
            addf(A, bi, npi);
            addf(B, bh, nph);
            gates(A, B, Hs, H);
            tanh_quant(Hs, Q, H);
            int mh = list_changes(Q, HH, H, thr, IX, VL);
            if (kern[1] == EVENT) {
                ev_graded(&op[1], IX, VL, mh, ACH);
                if (cnt) { cnt->bytes += (double)mh * nph; cnt->mac_done += (double)mh * nph; }
            }
            if (kern[2] == EVENT) {
                ev_graded(&op[2], IX, VL, mh, ACO);
                if (cnt) { cnt->bytes += (double)mh * npo; cnt->mac_done += (double)mh * npo; }
            } else apply(&op[2], (const uint8_t *)HH, DENSE, S8, ACO, cnt);
            to_real(&op[2], ACO, Y, 1.f / 127.f);
            addf(Y, bo, npo);
            if (cnt) {
                cnt->ev_x += mx;
                cnt->ev_h += mh;
                cnt->ops += (double)mx * 3 * H + (double)mh * (3 * H + V);
            }
        } else { /* G_SNN */
            memcpy(XB, emb_i + (size_t)ch * E, E);
            apply(&op[0], XB, kern[0], BIN, ACI, cnt);
            to_real(&op[0], ACI, A0, 1.f);
            addf(A0, bi, npi);
            if (cnt) {
                double nz = 0;
                for (int j = 0; j < E; j++) nz += XB[j] != 0;
                cnt->sops += nz * 3 * H;
            }
            memset(NS, 0, Hp * sizeof *NS);
            for (int u = 0; u < T; u++) {
                if (cnt) {
                    double nz = 0;
                    for (int j = 0; j < H; j++) nz += MSG[j] != 0;
                    cnt->sops += nz * 3 * H;
                }
                apply(&op[1], MSG, kern[1], BIN, ACH, cnt);
                to_real(&op[1], ACH, B, 1.f);
                addf(B, bh, nph);
                gates(A0, B, Hs, H);
                for (int i = 0; i < H; i++) {
                    int f = Hs[i] - th[i] >= 0.f;
                    MSG[i] = (uint8_t)f;
                    NS[i] += f;
                }
                if (cnt) {
                    double nz = 0;
                    for (int j = 0; j < H; j++) nz += MSG[j] != 0;
                    cnt->sops += nz * V;
                }
            }
            if (T == 1) apply(&op[2], MSG, kern[2], BIN, ACO, cnt);
            else {
                for (int i = 0; i < H; i++) CNT8[i] = (uint8_t)NS[i];
                memset(CNT8 + H, 0, 64);
                apply(&op[2], CNT8, kern[2], U8, ACO, cnt);
            }
            to_real(&op[2], ACO, Y, gain / T);
            addf(Y, bo, npo);
        }
        if (pred) pred[s] = argmax(Y, V);
        if (cnt) {
            cnt->nll += nll(Y, V, text[s + 1]);
            cnt->chars += 1;
        }
    }
    return now() - t0;
}
