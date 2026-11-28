/* Matched non-spiking and spiking inference on one processor core.
 *
 * Both sides call the same matrix routines. Three ways of doing a matrix-vector product:
 *   DENSE  every weight is used (the usual clocked sweep)
 *   SKIP   blocks of 4 inputs that are all zero are skipped (vector build only)
 *   EVENT  a list of non-zero inputs is made and one weight column is added for each
 * With binary spikes the EVENT routine needs no multiplication.
 *
 * Build:  vector  gcc -O3 -march=native -ffp-contract=off -fPIC -shared kern.c -o libvec.so -lmvec -lm
 *         scalar  gcc -O2 -funroll-loops -fno-tree-vectorize -fno-tree-slp-vectorize -ffp-contract=off -DSCALAR -fPIC -shared kern.c -o libsc.so -lm
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifndef SCALAR
#include <immintrin.h>
extern __m512 _ZGVeN16v_expf(__m512);
#endif

enum { DENSE = 0, SKIP = 1, EVENT = 2 };
enum { ANN_INT = 0, ANN_FLOAT = 1, SNN_DIRECT = 2, SNN_RATE = 3, SNN_CONV = 4 };
enum { U8 = 0, S8 = 1, BIN = 2 };          /* kind of input values */

typedef struct {
    int conv, nin, nout, np;               /* nout: outputs per position (real); np: padded to 16 */
    int h, w, cin, k, stride, pad, oh, ow; /* convolution shape (HWC order) */
    int patch, ng;                         /* inputs per output position; groups of 4 */
    const int8_t *pack;                    /* [nb][ng][16 outputs][4 inputs] */
    const int8_t *col;                     /* [patch][np] */
    const int8_t *row;                     /* [np][patch] */
    const float *fcol;                     /* [patch][np] float weights */
    const float *scale;                    /* [np] integer sum -> real value, per output */
    const int32_t *colsum;                 /* [np] sum of weights of each output */
    const float *bias;                     /* [np] or NULL */
} Op;

typedef struct { double sops, updates, analog, in_nz[8], calls[8]; } Count;

static inline int npos(const Op *p) { return p->conv ? p->oh * p->ow : 1; }
static inline int nacc(const Op *p) { return npos(p) * p->np; }

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e9 + t.tv_nsec;
}

/* ------------------------------------------------------------------ matrix routines */
#ifndef SCALAR
/* Weights of each chunk of N output blocks are stored together as [group][N][64 bytes], so the
 * inner loop reads them in order. Chunk sizes are 16, 8, 4, 2, 1. */
#define BLOCKS(N, SKIPZ)                                                                   \
    do {                                                                                   \
        __m512i a[N];                                                                      \
        for (int b = 0; b < N; b++) a[b] = _mm512_loadu_si512(acc + 16 * (b0 + b));        \
        for (int g = 0; g < ng; g++) {                                                     \
            int32_t v;                                                                     \
            memcpy(&v, x + 4 * g, 4);                                                      \
            if (SKIPZ && !v) continue;                                                     \
            __m512i xv = _mm512_set1_epi32(v);                                             \
            for (int b = 0; b < N; b++)                                                    \
                a[b] = _mm512_dpbusd_epi32(a[b], xv,                                       \
                    _mm512_loadu_si512(w + ((size_t)g * N + b) * 64));                     \
        }                                                                                  \
        for (int b = 0; b < N; b++) _mm512_storeu_si512(acc + 16 * (b0 + b), a[b]);        \
        w += (size_t)ng * N * 64;                                                          \
        b0 += N;                                                                           \
    } while (0)

/* one or two blocks: four groups are summed side by side so that additions do not wait on
 * each other */
#define SMALL1(N, SKIPZ, G, U)                                                             \
    do {                                                                                   \
        int32_t v;                                                                         \
        memcpy(&v, x + 4 * (G), 4);                                                        \
        if (!(SKIPZ && !v)) {                                                              \
            __m512i xv = _mm512_set1_epi32(v);                                             \
            for (int b = 0; b < N; b++)                                                    \
                a[U][b] = _mm512_dpbusd_epi32(a[U][b], xv,                                 \
                    _mm512_loadu_si512(w + ((size_t)(G) * N + b) * 64));                   \
        }                                                                                  \
    } while (0)

#define SMALL(N, SKIPZ)                                                                    \
    do {                                                                                   \
        __m512i a[4][N];                                                                   \
        for (int u = 0; u < 4; u++)                                                        \
            for (int b = 0; b < N; b++)                                                    \
                a[u][b] = u ? _mm512_setzero_si512() : _mm512_loadu_si512(acc + 16 * (b0 + b)); \
        int g = 0;                                                                         \
        for (; g + 4 <= ng; g += 4)                                                        \
            for (int u = 0; u < 4; u++) SMALL1(N, SKIPZ, g + u, u);                        \
        for (; g < ng; g++) SMALL1(N, SKIPZ, g, 0);                                        \
        for (int b = 0; b < N; b++)                                                        \
            _mm512_storeu_si512(acc + 16 * (b0 + b), _mm512_add_epi32(                     \
                _mm512_add_epi32(a[0][b], a[1][b]), _mm512_add_epi32(a[2][b], a[3][b])));  \
        w += (size_t)ng * N * 64;                                                          \
        b0 += N;                                                                           \
    } while (0)

static inline void pass(const Op *p, const uint8_t *x, int32_t *acc, int skip) {
    const int nb = p->np / 16, ng = p->ng;
    const int8_t *w = p->pack;
    int b0 = 0;
    while (nb - b0 >= 16) { if (skip) BLOCKS(16, 1); else BLOCKS(16, 0); }
    if (nb - b0 >= 8) { if (skip) BLOCKS(8, 1); else BLOCKS(8, 0); }
    if (nb - b0 >= 4) { if (skip) BLOCKS(4, 1); else BLOCKS(4, 0); }
    if (nb - b0 >= 2) { if (skip) SMALL(2, 1); else SMALL(2, 0); }
    if (nb - b0 >= 1) { if (skip) SMALL(1, 1); else SMALL(1, 0); }
}

/* dense convolution: P output positions at once, NB (1 or 2) blocks of output channels */
#define CONVP(P, NB)                                                                       \
    do {                                                                                   \
        __m512i a[P][NB];                                                                  \
        for (int q = 0; q < P; q++)                                                        \
            for (int b = 0; b < NB; b++) a[q][b] = _mm512_setzero_si512();                 \
        for (int g = 0; g < p->ng; g++) {                                                  \
            __m512i wv[NB];                                                                \
            for (int b = 0; b < NB; b++)                                                   \
                wv[b] = _mm512_loadu_si512(p->pack + ((size_t)g * NB + b) * 64);           \
            for (int q = 0; q < P; q++) {                                                  \
                int32_t v;                                                                 \
                memcpy(&v, patches + (size_t)q * p->ng * 4 + 4 * g, 4);                    \
                __m512i xv = _mm512_set1_epi32(v);                                         \
                for (int b = 0; b < NB; b++) a[q][b] = _mm512_dpbusd_epi32(a[q][b], xv, wv[b]); \
            }                                                                              \
        }                                                                                  \
        for (int q = 0; q < P; q++)                                                        \
            for (int b = 0; b < NB; b++)                                                   \
                _mm512_storeu_si512(acc + (size_t)q * p->np + 16 * b, a[q][b]);            \
    } while (0)

static inline void add_col(int32_t *acc, const int8_t *w, int np) {
    for (int o = 0; o < np; o += 16) {
        __m512i c = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(w + o)));
        _mm512_storeu_si512(acc + o, _mm512_add_epi32(_mm512_loadu_si512(acc + o), c));
    }
}

static inline void add_col_mul(int32_t *acc, const int8_t *w, int np, int x) {
    __m512i xv = _mm512_set1_epi32(x);
    for (int o = 0; o < np; o += 16) {
        __m512i c = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(w + o)));
        c = _mm512_mullo_epi32(c, xv);
        _mm512_storeu_si512(acc + o, _mm512_add_epi32(_mm512_loadu_si512(acc + o), c));
    }
}

/* fully connected, binary spikes: 16-bit running sums held in registers, 32 outputs per add.
 * At most 256 columns are summed before widening, so the 16-bit sums cannot overflow. */
#define BIN16(R)                                                                           \
    do {                                                                                   \
        __m512i t[R];                                                                      \
        for (int r = 0; r < R; r++) t[r] = _mm512_setzero_si512();                         \
        for (int e = e0; e < e1; e++) {                                                    \
            const int8_t *w = p->col + (size_t)idx[e] * np + o0;                           \
            for (int r = 0; r < R; r++)                                                    \
                t[r] = _mm512_add_epi16(t[r], _mm512_cvtepi8_epi16(                        \
                    _mm256_loadu_si256((const __m256i *)(w + 32 * r))));                   \
        }                                                                                  \
        for (int r = 0; r < R; r++) {                                                      \
            int o = o0 + 32 * r;                                                           \
            int32_t *d = acc + o;                                                          \
            _mm512_storeu_si512(d, _mm512_add_epi32(_mm512_loadu_si512(d),                 \
                _mm512_cvtepi16_epi32(_mm512_castsi512_si256(t[r]))));                     \
            if (o + 16 < np)                                                               \
                _mm512_storeu_si512(d + 16, _mm512_add_epi32(_mm512_loadu_si512(d + 16),   \
                    _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(t[r], 1))));           \
        }                                                                                  \
    } while (0)

static void fc_event_bin(const Op *p, const int32_t *idx, int m, int32_t *acc) {
    const int np = p->np;
    for (int e0 = 0; e0 < m; e0 += 256) {
        int e1 = m - e0 > 256 ? e0 + 256 : m;
        int o0 = 0;
        while (np - o0 >= 256) { BIN16(8); o0 += 256; }
        int rest = (np - o0 + 31) / 32;
        switch (rest) {
        case 8: BIN16(8); break;
        case 7: BIN16(7); break;
        case 6: BIN16(6); break;
        case 5: BIN16(5); break;
        case 4: BIN16(4); break;
        case 3: BIN16(3); break;
        case 2: BIN16(2); break;
        case 1: BIN16(1); break;
        }
    }
}

/* fully connected, graded events: 32-bit sums held in registers across all events */
#define MUL32(R)                                                                           \
    do {                                                                                   \
        __m512i t[R];                                                                      \
        for (int r = 0; r < R; r++) t[r] = _mm512_loadu_si512(acc + o0 + 16 * r);          \
        for (int e = 0; e < m; e++) {                                                      \
            int j = idx[e];                                                                \
            __m512i xv = _mm512_set1_epi32(sgn ? (int8_t)x[j] : x[j]);                     \
            const int8_t *w = p->col + (size_t)j * np + o0;                                \
            for (int r = 0; r < R; r++)                                                    \
                t[r] = _mm512_add_epi32(t[r], _mm512_mullo_epi32(xv, _mm512_cvtepi8_epi32( \
                    _mm_loadu_si128((const __m128i *)(w + 16 * r)))));                     \
        }                                                                                  \
        for (int r = 0; r < R; r++) _mm512_storeu_si512(acc + o0 + 16 * r, t[r]);          \
    } while (0)

static void fc_event_mul(const Op *p, const uint8_t *x, int sgn, const int32_t *idx, int m, int32_t *acc) {
    const int np = p->np;
    int o0 = 0;
    while (np - o0 >= 128) { MUL32(8); o0 += 128; }
    switch ((np - o0) / 16) {
    case 7: MUL32(7); break;
    case 6: MUL32(6); break;
    case 5: MUL32(5); break;
    case 4: MUL32(4); break;
    case 3: MUL32(3); break;
    case 2: MUL32(2); break;
    case 1: MUL32(1); break;
    }
}

/* write the indices of non-zero bytes of x[0..n) into idx; n is rounded up to 64 */
static inline int events(const uint8_t *x, int n, int32_t *idx) {
    int m = 0;
    for (int i = 0; i < n; i += 64) {
        __mmask64 k = (n - i >= 64) ? ~0ULL : ((1ULL << (n - i)) - 1);
        __m512i v = _mm512_maskz_loadu_epi8(k, x + i);
        uint64_t nz = _mm512_test_epi8_mask(v, v);
        while (nz) { idx[m++] = i + __builtin_ctzll(nz); nz &= nz - 1; }
    }
    return m;
}
#else
static inline void add_col(int32_t *acc, const int8_t *w, int np) {
    for (int o = 0; o < np; o++) acc[o] += w[o];
}
static inline void add_col_mul(int32_t *acc, const int8_t *w, int np, int x) {
    for (int o = 0; o < np; o++) acc[o] += w[o] * x;
}
static inline int events(const uint8_t *x, int n, int32_t *idx) {
    int m = 0;
    for (int i = 0; i < n; i++)
        if (x[i]) idx[m++] = i;
    return m;
}
#endif

static int32_t IDX[1 << 15];
static uint8_t PATCH[4096], PADBUF[1 << 16];
#ifndef SCALAR
static uint8_t OFFS[1 << 14] __attribute__((aligned(64)));
#endif

/* one output position: x holds p->patch values (zero padded to ng*4) */
static inline void block_matvec(const Op *p, const uint8_t *x, int32_t *acc, int kern, int kind) {
#ifndef SCALAR
    pass(p, x, acc, kern == SKIP);
#else
    (void)kern;
    int o = 0;
    for (; o + 4 <= p->nout; o += 4) {            /* four outputs share each input load */
        const int8_t *w0 = p->row + (size_t)o * p->patch, *w1 = w0 + p->patch;
        const int8_t *w2 = w1 + p->patch, *w3 = w2 + p->patch;
        int32_t s0 = acc[o], s1 = acc[o + 1], s2 = acc[o + 2], s3 = acc[o + 3];
        if (kind == S8)
            for (int j = 0; j < p->patch; j++) {
                int v = (int8_t)x[j];
                s0 += w0[j] * v; s1 += w1[j] * v; s2 += w2[j] * v; s3 += w3[j] * v;
            }
        else
            for (int j = 0; j < p->patch; j++) {
                int v = x[j];
                s0 += w0[j] * v; s1 += w1[j] * v; s2 += w2[j] * v; s3 += w3[j] * v;
            }
        acc[o] = s0; acc[o + 1] = s1; acc[o + 2] = s2; acc[o + 3] = s3;
    }
    for (; o < p->nout; o++) {
        const int8_t *w = p->row + (size_t)o * p->patch;
        int32_t s = acc[o];
        if (kind == S8) for (int j = 0; j < p->patch; j++) s += w[j] * (int8_t)x[j];
        else            for (int j = 0; j < p->patch; j++) s += w[j] * x[j];
        acc[o] = s;
    }
#endif
}

/* acc = W x (integers). kind says what the bytes of x are. */
static void matvec(const Op *p, const uint8_t *x, int32_t *acc, int kern, int kind) {
    int total = nacc(p);
#ifdef SCALAR
    if (kern == SKIP) kern = DENSE;
#endif
    if (kern == EVENT) {
        memset(acc, 0, total * sizeof *acc);
        if (!p->conv) {
            int m = events(x, p->nin, IDX);
#ifndef SCALAR
            if (kind == BIN) fc_event_bin(p, IDX, m, acc);
            else fc_event_mul(p, x, kind == S8, IDX, m, acc);
            return;
#endif
            for (int e = 0; e < m; e++) {
                int j = IDX[e];
                const int8_t *w = p->col + (size_t)j * p->np;
                if (kind == BIN) add_col(acc, w, p->np);
                else add_col_mul(acc, w, p->np, kind == S8 ? (int8_t)x[j] : x[j]);
            }
        } else {
            int m = events(x, p->h * p->w * p->cin, IDX);
            for (int e = 0; e < m; e++) {
                int j = IDX[e], c = j % p->cin, ix = (j / p->cin) % p->w, iy = j / p->cin / p->w;
                int y0 = (iy + p->pad - p->k + p->stride) / p->stride, y1 = (iy + p->pad) / p->stride;
                int x0 = (ix + p->pad - p->k + p->stride) / p->stride, x1 = (ix + p->pad) / p->stride;
                if (iy + p->pad - p->k + 1 <= 0) y0 = 0;
                if (ix + p->pad - p->k + 1 <= 0) x0 = 0;
                if (y1 >= p->oh) y1 = p->oh - 1;
                if (x1 >= p->ow) x1 = p->ow - 1;
                for (int oy = y0; oy <= y1; oy++)
                    for (int ox = x0; ox <= x1; ox++) {
                        int ky = iy + p->pad - oy * p->stride, kx = ix + p->pad - ox * p->stride;
                        const int8_t *w = p->col + (size_t)((ky * p->k + kx) * p->cin + c) * p->np;
                        int32_t *a = acc + (size_t)(oy * p->ow + ox) * p->np;
                        if (kind == BIN) add_col(a, w, p->np);
                        else add_col_mul(a, w, p->np, x[j]);
                    }
            }
        }
        return;
    }
    /* DENSE and SKIP. Signed inputs are shifted by 128 for the unsigned-by-signed instruction. */
#ifndef SCALAR
    if (kind == S8) {
        for (int o = 0; o < p->np; o += 16)
            _mm512_storeu_si512(acc + o, _mm512_mullo_epi32(_mm512_set1_epi32(-128),
                                                            _mm512_loadu_si512(p->colsum + o)));
        __m512i flip = _mm512_set1_epi8((char)0x80);
        for (int j = 0; j < p->ng * 4; j += 64)      /* inputs are readable in blocks of 64 */
            _mm512_store_si512(OFFS + j, _mm512_xor_si512(_mm512_loadu_si512(x + j), flip));
        pass(p, OFFS, acc, 0);
        return;
    }
#endif
    memset(acc, 0, total * sizeof *acc);
    if (!p->conv) { block_matvec(p, x, acc, kern, kind); return; }
    int pw = p->w + 2 * p->pad, rowlen = p->k * p->cin;
    memset(PADBUF, 0, (size_t)(p->h + 2 * p->pad) * pw * p->cin);
    for (int y = 0; y < p->h; y++)
        memcpy(PADBUF + (size_t)((y + p->pad) * pw + p->pad) * p->cin,
               x + (size_t)y * p->w * p->cin, (size_t)p->w * p->cin);
    memset(PATCH, 0, p->ng * 4);
#ifndef SCALAR
    if (kern == DENSE && p->np <= 32) {
        static uint8_t patches[8 * 512];
        int n = npos(p), plen = p->ng * 4;
        memset(patches, 0, (size_t)8 * plen);
        for (int pos = 0; pos < n; pos += 8) {
            int P = n - pos >= 8 ? 8 : n - pos;
            for (int q = 0; q < P; q++) {
                int oy = (pos + q) / p->ow, ox = (pos + q) % p->ow;
                for (int ky = 0; ky < p->k; ky++)
                    memcpy(patches + (size_t)q * plen + ky * rowlen,
                           PADBUF + (size_t)((oy * p->stride + ky) * pw + ox * p->stride) * p->cin, rowlen);
            }
            int32_t *out = acc;
            acc += (size_t)pos * p->np;
            if (P == 8) { if (p->np == 16) CONVP(8, 1); else CONVP(8, 2); }
            else if (P == 4) { if (p->np == 16) CONVP(4, 1); else CONVP(4, 2); }
            else for (int q = 0; q < P; q++) block_matvec(p, patches + (size_t)q * plen, acc + (size_t)q * p->np, DENSE, kind);
            acc = out;
        }
        return;
    }
#endif
    for (int oy = 0; oy < p->oh; oy++)
        for (int ox = 0; ox < p->ow; ox++) {
            for (int ky = 0; ky < p->k; ky++)
                memcpy(PATCH + ky * rowlen,
                       PADBUF + (size_t)((oy * p->stride + ky) * pw + ox * p->stride) * p->cin, rowlen);
            block_matvec(p, PATCH, acc + (size_t)(oy * p->ow + ox) * p->np, kern, kind);
        }
}

/* floating-point dense product, for the unquantised conventional network */
static void matvec_f(const Op *p, const float *x, float *acc) {
    static float PF[1 << 16], PATCHF[4096];
    int np = p->np;
    memset(acc, 0, nacc(p) * sizeof *acc);
    int pw = p->w + 2 * p->pad, rowlen = p->k * p->cin;
    if (p->conv) {
        memset(PF, 0, (size_t)(p->h + 2 * p->pad) * pw * p->cin * sizeof(float));
        for (int y = 0; y < p->h; y++)
            memcpy(PF + (size_t)((y + p->pad) * pw + p->pad) * p->cin, x + (size_t)y * p->w * p->cin,
                   (size_t)p->w * p->cin * sizeof(float));
    }
    for (int pos = 0; pos < npos(p); pos++) {
        const float *in = x;
        float *a = acc + (size_t)pos * np;
        if (p->conv) {
            int oy = pos / p->ow, ox = pos % p->ow;
            for (int ky = 0; ky < p->k; ky++)
                memcpy(PATCHF + ky * rowlen,
                       PF + (size_t)((oy * p->stride + ky) * pw + ox * p->stride) * p->cin,
                       rowlen * sizeof(float));
            in = PATCHF;
        }
#ifndef SCALAR
        int nb = np / 16, b0 = 0;
#define FB(N)                                                                              \
        do {                                                                               \
            __m512 r[N];                                                                   \
            for (int b = 0; b < N; b++) r[b] = _mm512_loadu_ps(a + 16 * (b0 + b));         \
            for (int j = 0; j < p->patch; j++) {                                           \
                __m512 xv = _mm512_set1_ps(in[j]);                                         \
                const float *w = p->fcol + (size_t)j * np + 16 * b0;                       \
                for (int b = 0; b < N; b++)                                                \
                    r[b] = _mm512_fmadd_ps(xv, _mm512_loadu_ps(w + 16 * b), r[b]);         \
            }                                                                              \
            for (int b = 0; b < N; b++) _mm512_storeu_ps(a + 16 * (b0 + b), r[b]);         \
        } while (0)
        for (; b0 + 8 <= nb; b0 += 8) FB(8);
        for (; b0 + 4 <= nb; b0 += 4) FB(4);
        for (; b0 + 2 <= nb; b0 += 2) FB(2);
        for (; b0 < nb; b0++) FB(1);
#else
        for (int j = 0; j < p->patch; j++) {
            const float *w = p->fcol + (size_t)j * np;
            for (int o = 0; o < p->nout; o++) a[o] += in[j] * w[o];
        }
#endif
    }
}

/* ------------------------------------------------------------------ neuron routines */
/* real input current of each neuron: integer sum times the per-output weight scale */
static void to_real(const Op *p, const int32_t *acc, float *z, float inscale) {
    int np = p->np;
    for (int pos = 0; pos < npos(p); pos++) {
        const int32_t *a = acc + (size_t)pos * np;
        float *o = z + (size_t)pos * np;
#ifndef SCALAR
        __m512 s = _mm512_set1_ps(inscale);
        for (int i = 0; i < np; i += 16)
            _mm512_storeu_ps(o + i, _mm512_mul_ps(_mm512_mul_ps(
                _mm512_cvtepi32_ps(_mm512_loadu_si512(a + i)), _mm512_loadu_ps(p->scale + i)), s));
#else
        for (int i = 0; i < np; i++) o[i] = (float)a[i] * p->scale[i] * inscale;
#endif
    }
}

static void relu_quant(const float *z, uint8_t *y, int n, float inv) {
#ifndef SCALAR
    __m512 s = _mm512_set1_ps(inv);
    for (int i = 0; i < n; i += 16) {
        __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(z + i), s));
        q = _mm512_min_epi32(_mm512_max_epi32(q, _mm512_setzero_si512()), _mm512_set1_epi32(255));
        _mm_storeu_si128((__m128i *)(y + i), _mm512_cvtepi32_epi8(q));
    }
#else
    for (int i = 0; i < n; i++) {
        long q = lrintf(z[i] * inv);
        y[i] = q < 0 ? 0 : q > 255 ? 255 : q;
    }
#endif
}

/* per-neuron decay and threshold (spiking) or decay and input gain (leaky tanh);
 * NULL keeps the original behaviour */
static const float *BETAV = NULL, *THV = NULL;
void set_neurons(const float *beta, const float *th) { BETAV = beta; THV = th; }

/* v = beta v + z; spike if v >= th; reset by subtraction */
static void lif_vec(float *v, const float *z, uint8_t *s, int n) {
#ifndef SCALAR
    for (int i = 0; i < n; i += 16) {
        __m512 th = _mm512_loadu_ps(THV + i);
        __m512 u = _mm512_add_ps(_mm512_mul_ps(_mm512_loadu_ps(BETAV + i), _mm512_loadu_ps(v + i)), _mm512_loadu_ps(z + i));
        __mmask16 k = _mm512_cmp_ps_mask(u, th, _CMP_GE_OQ);
        _mm512_storeu_ps(v + i, _mm512_mask_sub_ps(u, k, u, th));
        _mm_storeu_si128((__m128i *)(s + i), _mm_maskz_set1_epi8(k, 1));
    }
#else
    for (int i = 0; i < n; i++) {
        float u = BETAV[i] * v[i] + z[i];
        s[i] = u >= THV[i];
        v[i] = s[i] ? u - THV[i] : u;
    }
#endif
}

/* leaky integrate-and-fire: v = beta v + z; spike if v >= 1; reset by subtraction */
static void lif(float *v, const float *z, uint8_t *s, int n, float beta) {
#ifndef SCALAR
    __m512 b = _mm512_set1_ps(beta), one = _mm512_set1_ps(1.f);
    for (int i = 0; i < n; i += 16) {
        __m512 u = _mm512_add_ps(_mm512_mul_ps(b, _mm512_loadu_ps(v + i)), _mm512_loadu_ps(z + i));
        __mmask16 k = _mm512_cmp_ps_mask(u, one, _CMP_GE_OQ);
        _mm512_storeu_ps(v + i, _mm512_mask_sub_ps(u, k, u, one));
        _mm_storeu_si128((__m128i *)(s + i), _mm_maskz_set1_epi8(k, 1));
    }
#else
    for (int i = 0; i < n; i++) {
        float u = beta * v[i] + z[i];
        s[i] = u >= 1.f;
        v[i] = s[i] ? u - 1.f : u;
    }
#endif
}

/* threshold and reset only (converted networks: input arrives after the spike test) */
static void fire(float *v, uint8_t *s, int n) {
#ifndef SCALAR
    __m512 one = _mm512_set1_ps(1.f);
    for (int i = 0; i < n; i += 16) {
        __m512 u = _mm512_loadu_ps(v + i);
        __mmask16 k = _mm512_cmp_ps_mask(u, one, _CMP_GE_OQ);
        _mm512_storeu_ps(v + i, _mm512_mask_sub_ps(u, k, u, one));
        _mm_storeu_si128((__m128i *)(s + i), _mm_maskz_set1_epi8(k, 1));
    }
#else
    for (int i = 0; i < n; i++) {
        s[i] = v[i] >= 1.f;
        if (s[i]) v[i] -= 1.f;
    }
#endif
}

static void addf(float *a, const float *b, int n) {
#ifndef SCALAR
    for (int i = 0; i < n; i += 16)
        _mm512_storeu_ps(a + i, _mm512_add_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)));
#else
    for (int i = 0; i < n; i++) a[i] += b[i];
#endif
}

static int argmax(const float *v, int n) {
    int b = 0;
    for (int i = 1; i < n; i++)
        if (v[i] > v[b]) b = i;
    return b;
}

static void tally(Count *c, int l, const Op *p, const uint8_t *x, int analog) {
    if (!c) return;
    double nz = 0, ops = 0;
    if (!p->conv) {
        for (int j = 0; j < p->nin; j++) nz += x[j] != 0;
        ops = nz * p->nout;
    } else {
        for (int iy = 0; iy < p->h; iy++)
            for (int ix = 0; ix < p->w; ix++) {
                int ny = 0, nx = 0;
                for (int o = 0; o < p->oh; o++) { int k = iy + p->pad - o * p->stride; ny += k >= 0 && k < p->k; }
                for (int o = 0; o < p->ow; o++) { int k = ix + p->pad - o * p->stride; nx += k >= 0 && k < p->k; }
                for (int ch = 0; ch < p->cin; ch++)
                    if (x[(iy * p->w + ix) * p->cin + ch]) { nz += 1; ops += (double)ny * nx * p->nout; }
            }
    }
    if (analog) c->analog += ops; else c->sops += ops;
    c->in_nz[l] += nz;
    c->calls[l] += 1;
}

/* ------------------------------------------------------------------ feed-forward networks */
#define MAXL 4
#define BUF 16384
#define AL __attribute__((aligned(64)))
static int32_t ACC[BUF] AL;
static float Z[BUF] AL, V[MAXL][BUF] AL, CUR[BUF] AL, OUT[BUF] AL;
static uint8_t X[MAXL + 1][BUF] AL, SP[MAXL][BUF] AL;

/* mode      ANN_INT, ANN_FLOAT, SNN_DIRECT, SNN_RATE, SNN_CONV
 * pix       n x 784 pixel bytes (value = byte/255)
 * rate      n x T x 784 input spikes (rate coding only)
 * inv       conventional network: 1/step of each layer's 8-bit output
 * forced    NULL, or random spikes (MAXL x BUF x nforced) that replace the spikes of every
 *           layer, to measure run time at a chosen activity level
 * returns nanoseconds for all n inputs */
double ff_run(const Op *op, int nl, int mode, int T, float beta, int n, const uint8_t *pix,
              const uint8_t *rate, const float *inv, const int *kern, const uint8_t *forced,
              int nforced, int32_t *pred, Count *cnt) {
    double t0 = now();
    for (int s = 0; s < n; s++) {
        const uint8_t *px = pix + (size_t)s * 784;
        int nlast = nacc(&op[nl - 1]);
        memset(OUT, 0, nlast * sizeof(float));
        if (mode == ANN_INT) {
            memset(X[0], 0, 800);
            memcpy(X[0], px, 784);
            float insc = 1.f / 255.f;
            for (int l = 0; l < nl; l++) {
                int total = nacc(&op[l]);
                tally(cnt, l, &op[l], X[l], 0);
                matvec(&op[l], X[l], ACC, kern[l], U8);
                to_real(&op[l], ACC, Z, insc);
                if (l == nl - 1) { addf(OUT, Z, total); break; }
                relu_quant(Z, X[l + 1], total, inv[l]);
                if (op[l].conv && op[l].nout < op[l].np)   /* fewer than 16n channels: drop the padding */
                    for (int q = 1; q < npos(&op[l]); q++)
                        memmove(X[l + 1] + (size_t)q * op[l].nout, X[l + 1] + (size_t)q * op[l].np, op[l].nout);
                insc = 1.f / inv[l];
            }
        } else if (mode == ANN_FLOAT) {
            static float F[MAXL + 1][BUF];
            for (int j = 0; j < 784; j++) F[0][j] = px[j] / 255.f;
            for (int l = 0; l < nl; l++) {
                int total = nacc(&op[l]);
                matvec_f(&op[l], F[l], Z);
                if (l == nl - 1) { addf(OUT, Z, total); break; }
                for (int i = 0; i < total; i++) F[l + 1][i] = Z[i] > 0 ? Z[i] : 0;
            }
        } else {
            for (int l = 0; l < nl; l++) {
                memset(V[l], 0, nacc(&op[l]) * sizeof(float));
                memset(SP[l], 0, nacc(&op[l]) + 64);
            }
            memset(X[0], 0, 800);
            if (mode != SNN_RATE) {            /* pixel values as input current, computed once */
                memcpy(X[0], px, 784);
                tally(cnt, 0, &op[0], X[0], 1);
                matvec(&op[0], X[0], ACC, kern[0], U8);
                to_real(&op[0], ACC, CUR, 1.f / 255.f);
            }
            for (int t = 0; t < T; t++) {
                if (mode == SNN_CONV) {
                    /* every layer fires from its present potential, then spikes are delivered */
                    addf(V[0], CUR, nacc(&op[0]));
                    for (int l = 0; l < nl - 1; l++) {
                        float *v = V[l];
                        int total = nacc(&op[l]);
                        fire(v, SP[l], total);
                        if (cnt) cnt->updates += (double)npos(&op[l]) * op[l].nout;
                        if (forced) memcpy(SP[l], forced + ((size_t)((s + t) % nforced) * MAXL + l) * BUF, total);
                    }
                    if (cnt) cnt->updates += op[nl - 1].nout;
                    for (int l = 1; l < nl; l++) {
                        tally(cnt, l, &op[l], SP[l - 1], 0);
                        matvec(&op[l], SP[l - 1], ACC, kern[l], BIN);
                        to_real(&op[l], ACC, Z, 1.f);
                        addf(V[l], Z, nacc(&op[l]));
                    }
                } else {
                    const uint8_t *in = X[0];
                    if (mode == SNN_RATE) { memcpy(X[0], rate + ((size_t)s * T + t) * 784, 784); }
                    for (int l = 0; l < nl; l++) {
                        int total = nacc(&op[l]);
                        const float *z = Z;
                        if (l == 0 && mode == SNN_DIRECT) z = CUR;
                        else {
                            tally(cnt, l, &op[l], in, 0);
                            matvec(&op[l], in, ACC, kern[l], BIN);
                            to_real(&op[l], ACC, Z, 1.f);
                        }
                        if (cnt) cnt->updates += (double)npos(&op[l]) * op[l].nout;
                        if (l == nl - 1) { addf(OUT, z, total); break; }
                        lif(V[l], z, SP[l], total, beta);
                        if (forced) memcpy(SP[l], forced + ((size_t)((s + t) % nforced) * MAXL + l) * BUF, total);
                        in = SP[l];
                    }
                }
            }
            if (mode == SNN_CONV) memcpy(OUT, V[nl - 1], nlast * sizeof(float));
        }
        pred[s] = argmax(OUT, op[nl - 1].nout);
    }
    return now() - t0;
}

/* ------------------------------------------------------------------ recurrent networks */
static void vtanh(const float *x, float *y, int n) {
#ifndef SCALAR
    __m512 one = _mm512_set1_ps(1.f), two = _mm512_set1_ps(2.f), lim = _mm512_set1_ps(20.f);
    for (int i = 0; i < n; i += 16) {
        __m512 v = _mm512_min_ps(_mm512_max_ps(_mm512_loadu_ps(x + i), _mm512_sub_ps(_mm512_setzero_ps(), lim)), lim);
        __m512 e = _ZGVeN16v_expf(_mm512_mul_ps(two, v));
        _mm512_storeu_ps(y + i, _mm512_sub_ps(one, _mm512_div_ps(two, _mm512_add_ps(e, one))));
    }
#else
    for (int i = 0; i < n; i++) {
        float v = x[i] > 20 ? 20 : x[i] < -20 ? -20 : x[i];
        y[i] = 1.f - 2.f / (expf(2.f * v) + 1.f);
    }
#endif
}

static void vsig(const float *x, float *y, int n) {
#ifndef SCALAR
    __m512 one = _mm512_set1_ps(1.f), lim = _mm512_set1_ps(40.f);
    for (int i = 0; i < n; i += 16) {
        __m512 v = _mm512_min_ps(_mm512_max_ps(_mm512_loadu_ps(x + i), _mm512_sub_ps(_mm512_setzero_ps(), lim)), lim);
        __m512 e = _ZGVeN16v_expf(_mm512_sub_ps(_mm512_setzero_ps(), v));
        _mm512_storeu_ps(y + i, _mm512_div_ps(one, _mm512_add_ps(one, e)));
    }
#else
    for (int i = 0; i < n; i++) {
        float v = x[i] > 40 ? 40 : x[i] < -40 ? -40 : x[i];
        y[i] = 1.f / (1.f + expf(-v));
    }
#endif
}

static void quant_s8(const float *x, uint8_t *y, int n) {
#ifndef SCALAR
    __m512 s = _mm512_set1_ps(127.f);
    for (int i = 0; i < n; i += 16) {
        __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + i), s));
        _mm_storeu_si128((__m128i *)(y + i), _mm512_cvtepi32_epi8(q));
    }
#else
    for (int i = 0; i < n; i++) y[i] = (uint8_t)(int8_t)lrintf(x[i] * 127.f);
#endif
}

/* op[0]: input weights, op[1]: recurrent weights, op[2]: output weights.
 * lstm: 0 simple recurrent unit, 1 LSTM. mode: ANN_INT, ANN_FLOAT or SNN_DIRECT.
 * th: spike thresholds of the spiking LSTM. forced as in ff_run (one layer). */
double rec_run(const Op *op, int lstm, int mode, int steps, float beta, int n, const uint8_t *pix,
               const float *th, const int *kern, const uint8_t *forced, int nforced, int32_t *pred, Count *cnt) {
    static float A0[BUF] AL, A[BUF] AL, B[BUF] AL, H[BUF] AL, C[BUF] AL, G1[BUF] AL, G2[BUF] AL, G3[BUF] AL, G4[BUF] AL, F[BUF] AL, FH[BUF] AL;
    static uint8_t XR[64] AL, HQ[BUF] AL;
    int H_ = lstm ? op[1].nin : op[1].nout, np = (H_ + 15) / 16 * 16;
    int snn = mode == SNN_DIRECT;
    double t0 = now();
    for (int s = 0; s < n; s++) {
        memset(OUT, 0, op[2].np * sizeof(float));
        memset(C, 0, np * sizeof(float));
        memset(H, 0, np * sizeof(float));
        memset(HQ, 0, np + 64);
        memset(FH, 0, (np + 64) * sizeof(float));
        for (int t = 0; t < 28 * steps; t++) {
            const uint8_t *row = pix + (size_t)s * 784 + 28 * (t / steps);
            if (mode == ANN_FLOAT) {
                for (int j = 0; j < 28; j++) F[j] = row[j] / 255.f;
                matvec_f(&op[0], F, A);
                matvec_f(&op[1], FH, B);
            } else {
                if (t % steps == 0) {          /* input current: computed once per row, then held */
                    memset(XR, 0, sizeof XR);
                    memcpy(XR, row, 28);
                    tally(cnt, 0, &op[0], XR, snn);
                    matvec(&op[0], XR, ACC, kern[0], U8);
                    to_real(&op[0], ACC, A0, 1.f / 255.f);
                }
                memcpy(A, A0, op[0].np * sizeof(float));
                if (t > 0) tally(cnt, 1, &op[1], HQ, 0);
                matvec(&op[1], HQ, ACC, kern[1], snn ? BIN : S8);
                to_real(&op[1], ACC, B, snn ? 1.f : 1.f / 127.f);
            }
            int nz = op[0].np;
            addf(A, B, nz);
            if (op[0].bias) addf(A, op[0].bias, nz);
            if (lstm) {
                /* gate order i, f, g, o; each of H_ values */
                static float PART[4][BUF];
                for (int q = 0; q < 4; q++) memcpy(PART[q], A + q * H_, H_ * sizeof(float));
                vsig(PART[0], G1, np);
                vsig(PART[1], G2, np);
                vtanh(PART[2], G3, np);
                vsig(PART[3], G4, np);
                for (int i = 0; i < np; i++) C[i] = G2[i] * C[i] + G1[i] * G3[i];
                vtanh(C, H, np);
                for (int i = 0; i < np; i++) H[i] *= G4[i];
                if (snn) for (int i = 0; i < H_; i++) HQ[i] = H[i] >= th[i];
            } else if (snn) {
                if (BETAV) lif_vec(C, A, HQ, np); else lif(C, A, HQ, np, beta);
                memset(HQ + H_, 0, np - H_);
            } else if (BETAV) {              /* leaky tanh unit: v = beta v + g z; h = tanh(v) */
                for (int i = 0; i < np; i++) C[i] = BETAV[i] * C[i] + THV[i] * A[i];
                vtanh(C, H, np);
            } else {
                vtanh(A, H, np);
            }
            if (snn && cnt) cnt->updates += lstm ? 5 * H_ : H_;
            if (snn && forced) memcpy(HQ, forced + ((size_t)((s + t) % nforced) * MAXL) * BUF, H_);
            if (mode == ANN_INT) quant_s8(H, HQ, np);
            if (mode == ANN_FLOAT) {
                memcpy(FH, H, np * sizeof(float));
                matvec_f(&op[2], FH, Z);
            } else {
                tally(cnt, 2, &op[2], HQ, 0);
                matvec(&op[2], HQ, ACC, kern[2], snn ? BIN : S8);
                to_real(&op[2], ACC, Z, snn ? 1.f : 1.f / 127.f);
            }
            addf(OUT, Z, op[2].np);
        }
        pred[s] = argmax(OUT, op[2].nout);
    }
    return now() - t0;
}
