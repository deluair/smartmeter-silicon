/*
 * smartmeter_c_simd.c — Matched NEON-C SIMD Baseline for smartmeter-silicon
 *
 * Compiled with: clang -O3 -mcpu=native -Wall -Wextra -Werror
 *
 * Exact shared algorithm with dist/smartmeter_arm64 and smartmeter_c.c, using explicit
 * ARM64 NEON float64x2_t intrinsics (<arm_neon.h>) under `#if defined(__aarch64__)`,
 * including 4-wide dual-interleaved Stage 1 Pass 1 and 4-wide Stage 3 Pass 2 with restrict.
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define SMTR_MAGIC 0x52544D53u
#define SMTO_MAGIC 0x4F544D53u
#define MAX_FILE_BYTES (2ULL * 1024ULL * 1024ULL * 1024ULL)

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t G;
    uint32_t T;
    uint32_t R;
    uint32_t B;
    uint64_t N;
    uint64_t seed;
    double log_offset_c;
    uint32_t max_map_iters;
    uint32_t reserved[3];
} SmtrHeader;

typedef struct {
    uint32_t hh_id;
    uint16_t t_start;
    uint16_t t_len;
    uint64_t obs_offset;
} SmtrRun;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t G;
    uint32_t T;
    uint32_t R;
    uint32_t B;
    uint64_t N;
    uint64_t elapsed_ticks;
    uint64_t cntfrq_hz;
    uint64_t elapsed_ns;
    uint32_t map_iters;
    uint32_t reserved;
} SmtoHeader;

static inline int is_finite_f64(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

static inline uint64_t read_ticks(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v));
    return v;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline uint64_t read_cntfrq(void) {
#if defined(__aarch64__)
    uint64_t f;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
#else
    return 1000000000ULL;
#endif
}

static inline uint64_t ticks_to_ns(uint64_t ticks, uint64_t freq) {
    if (freq == 0) return 0;
    uint64_t sec = ticks / freq;
    uint64_t rem = ticks % freq;
    return sec * 1000000000ULL + (rem * 1000000000ULL) / freq;
}

static inline uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline __attribute__((always_inline)) double scalar_estrin_log(double x) {
    uint64_t xi;
    memcpy(&xi, &x, sizeof(xi));
    int64_t sub_adj = 0;
    if ((xi & 0x7FF0000000000000ULL) == 0ULL) {
        x *= 18014398509481984.0; /* 2^54 subnormal scaling */
        memcpy(&xi, &x, sizeof(xi));
        sub_adj = 54;
    }
    int64_t e = (int64_t)(xi >> 52) - 1023 - sub_adj;
    uint64_t mi = (xi & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL;
    double m;
    memcpy(&m, &mi, sizeof(m));
    if (m > 1.41421356237309504880) {
        m *= 0.5;
        e += 1;
    }
    double u = (m - 1.0) / (m + 1.0);
    double u2 = u * u;
    double u4 = u2 * u2;
    double u8 = u4 * u4;

    double p0 = fma(1.0 / 3.0, u2, 1.0);
    double p1 = fma(1.0 / 7.0, u2, 1.0 / 5.0);
    double p2 = fma(1.0 / 11.0, u2, 1.0 / 9.0);
    double p3 = fma(1.0 / 15.0, u2, 1.0 / 13.0);

    double q0 = fma(p1, u4, p0);
    double q1 = fma(p3, u4, p2);
    q1 = fma(1.0 / 17.0, u8, q1);
    double p = fma(q1, u8, q0);

    return fma((double)e, 0.69314718055994530942, (u + u) * p);
}

static void pretouch_pages(void *ptr, size_t nbytes) {
    volatile uint8_t *p = (volatile uint8_t *)ptr;
    for (size_t off = 0; off < nbytes; off += 4096) {
        p[off] = 0;
    }
}

#if defined(__aarch64__)
static inline __attribute__((always_inline)) float64x2_t neon_log_f64x2(float64x2_t x) {
    const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
    const uint64x2_t mant_mask = vdupq_n_u64(0x000FFFFFFFFFFFFFULL);
    const uint64x2_t one_exp = vdupq_n_u64(0x3FF0000000000000ULL);
    const uint64x2_t zero_u = vdupq_n_u64(0ULL);
    const int64x2_t bias = vdupq_n_s64(1023);
    const uint64x2_t sub54_u = vdupq_n_u64(54ULL);
    const float64x2_t two54 = vdupq_n_f64(18014398509481984.0); /* 2^54 */
    const float64x2_t sqrt2 = vdupq_n_f64(1.41421356237309504880);
    const float64x2_t half = vdupq_n_f64(0.5);
    const float64x2_t one = vdupq_n_f64(1.0);
    const float64x2_t ln2 = vdupq_n_f64(0.69314718055994530942);

    /* Branchless 2^54 subnormal scaling */
    uint64x2_t xi = vreinterpretq_u64_f64(x);
    uint64x2_t is_sub = vceqq_u64(vandq_u64(xi, exp_mask), zero_u);
    float64x2_t x_norm = vbslq_f64(is_sub, vmulq_f64(x, two54), x);
    uint64x2_t xni = vreinterpretq_u64_f64(x_norm);

    int64x2_t e = vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(xni, 52)), bias);
    e = vsubq_s64(e, vreinterpretq_s64_u64(vandq_u64(is_sub, sub54_u)));
    float64x2_t m = vreinterpretq_f64_u64(vorrq_u64(vandq_u64(xni, mant_mask), one_exp));

    uint64x2_t gt = vcgtq_f64(m, sqrt2);
    m = vbslq_f64(gt, vmulq_f64(m, half), m);
    e = vsubq_s64(e, vreinterpretq_s64_u64(gt)); /* gt is -1 when true, 0 when false */

    float64x2_t u = vdivq_f64(vsubq_f64(m, one), vaddq_f64(m, one));
    float64x2_t u2 = vmulq_f64(u, u);
    float64x2_t u4 = vmulq_f64(u2, u2);
    float64x2_t u8 = vmulq_f64(u4, u4);

    float64x2_t p0 = vfmaq_f64(one, vdupq_n_f64(1.0 / 3.0), u2);
    float64x2_t p1 = vfmaq_f64(vdupq_n_f64(1.0 / 5.0), vdupq_n_f64(1.0 / 7.0), u2);
    float64x2_t p2 = vfmaq_f64(vdupq_n_f64(1.0 / 9.0), vdupq_n_f64(1.0 / 11.0), u2);
    float64x2_t p3 = vfmaq_f64(vdupq_n_f64(1.0 / 13.0), vdupq_n_f64(1.0 / 15.0), u2);

    float64x2_t q0 = vfmaq_f64(p0, p1, u4);
    float64x2_t q1 = vfmaq_f64(p2, p3, u4);
    q1 = vfmaq_f64(q1, vdupq_n_f64(1.0 / 17.0), u8);
    float64x2_t p = vfmaq_f64(q0, q1, u8);

    float64x2_t log_m = vmulq_f64(vaddq_f64(u, u), p);
    return vfmaq_f64(log_m, vcvtq_f64_s64(e), ln2);
}
#endif

static __attribute__((noinline)) int stage1_pass1_4w(
    uint32_t R,
    double c_off,
    const SmtrRun *restrict runs,
    const double *restrict kwh,
    double *restrict y_log,
    double *restrict R_y_log,
    double *restrict R_y_kwh,
    double *restrict S_i,
    uint64_t *restrict zero_cnt_out,
    double *restrict total_y_log_out,
    double *restrict total_kwh_out
) {
    uint64_t zero_cnt = 0;
    double total_kwh = 0.0, total_y_log = 0.0;

#if defined(__aarch64__)
    const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
    const uint64x2_t mant_mask = vdupq_n_u64(0x000FFFFFFFFFFFFFULL);
    const uint64x2_t one_exp = vdupq_n_u64(0x3FF0000000000000ULL);
    const uint64x2_t zero_u = vdupq_n_u64(0ULL);
    const int64x2_t bias = vdupq_n_s64(1023);
    const uint64x2_t sub54_u = vdupq_n_u64(54ULL);
    const float64x2_t two54 = vdupq_n_f64(18014398509481984.0); /* 2^54 */
    const float64x2_t sqrt2 = vdupq_n_f64(1.41421356237309504880);
    const float64x2_t half = vdupq_n_f64(0.5);
    const float64x2_t one = vdupq_n_f64(1.0);
    const float64x2_t ln2 = vdupq_n_f64(0.69314718055994530942);
    const float64x2_t c3 = vdupq_n_f64(1.0 / 3.0);
    const float64x2_t c5 = vdupq_n_f64(1.0 / 5.0);
    const float64x2_t c7 = vdupq_n_f64(1.0 / 7.0);
    const float64x2_t c9 = vdupq_n_f64(1.0 / 9.0);
    const float64x2_t c11 = vdupq_n_f64(1.0 / 11.0);
    const float64x2_t c13 = vdupq_n_f64(1.0 / 13.0);
    const float64x2_t c15 = vdupq_n_f64(1.0 / 15.0);
    const float64x2_t c17 = vdupq_n_f64(1.0 / 17.0);
    const float64x2_t v_coff = vdupq_n_f64(c_off);
    const float64x2_t v_zero = vdupq_n_f64(0.0);
#endif

    for (uint32_t r = 0; r < R; r++) {
        uint32_t hh = runs[r].hh_id;
        uint32_t ts = runs[r].t_start;
        uint32_t tl = runs[r].t_len;
        const double *restrict kp = kwh + runs[r].obs_offset;
        double *restrict yp = y_log + runs[r].obs_offset;
        double *restrict ryl = R_y_log + ts;
        double *restrict ryk = R_y_kwh + ts;
        uint32_t k = 0;
#if defined(__aarch64__)
        float64x2_t acc_log = vdupq_n_f64(0.0);
        float64x2_t acc_kwh = vdupq_n_f64(0.0);

        /* 4-wide dual-interleaved Estrin ln with parallel fdiv.2d & 1 combined validity branch */
        for (; k + 3 < tl; k += 4) {
            float64x2_t va = vld1q_f64(kp + k);
            float64x2_t vb = vld1q_f64(kp + k + 2);

            uint64x2_t bad_a = vorrq_u64(
                vceqq_u64(vandq_u64(vreinterpretq_u64_f64(va), exp_mask), exp_mask),
                vcltzq_f64(va)
            );
            uint64x2_t bad_b = vorrq_u64(
                vceqq_u64(vandq_u64(vreinterpretq_u64_f64(vb), exp_mask), exp_mask),
                vcltzq_f64(vb)
            );
            uint64x2_t bad = vorrq_u64(bad_a, bad_b);
            if (__builtin_expect((vgetq_lane_u64(bad, 0) | vgetq_lane_u64(bad, 1)) != 0ULL, 0)) {
                return 7;
            }

            uint64x2_t z_ab = vaddq_u64(vceqq_f64(va, v_zero), vceqq_f64(vb, v_zero));
            zero_cnt -= (vgetq_lane_u64(z_ab, 0) + vgetq_lane_u64(z_ab, 1));

            acc_kwh = vaddq_f64(vaddq_f64(acc_kwh, va), vb);
            vst1q_f64(ryk + k, vaddq_f64(vld1q_f64(ryk + k), va));
            vst1q_f64(ryk + k + 2, vaddq_f64(vld1q_f64(ryk + k + 2), vb));

            float64x2_t xa = vaddq_f64(va, v_coff);
            float64x2_t xb = vaddq_f64(vb, v_coff);

            uint64x2_t is_sub_a = vceqq_u64(vandq_u64(vreinterpretq_u64_f64(xa), exp_mask), zero_u);
            uint64x2_t is_sub_b = vceqq_u64(vandq_u64(vreinterpretq_u64_f64(xb), exp_mask), zero_u);
            float64x2_t xna = vbslq_f64(is_sub_a, vmulq_f64(xa, two54), xa);
            float64x2_t xnb = vbslq_f64(is_sub_b, vmulq_f64(xb, two54), xb);
            uint64x2_t xnia = vreinterpretq_u64_f64(xna);
            uint64x2_t xnib = vreinterpretq_u64_f64(xnb);

            int64x2_t ea = vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(xnia, 52)), bias);
            int64x2_t eb = vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(xnib, 52)), bias);
            ea = vsubq_s64(ea, vreinterpretq_s64_u64(vandq_u64(is_sub_a, sub54_u)));
            eb = vsubq_s64(eb, vreinterpretq_s64_u64(vandq_u64(is_sub_b, sub54_u)));
            float64x2_t ma = vreinterpretq_f64_u64(vorrq_u64(vandq_u64(xnia, mant_mask), one_exp));
            float64x2_t mb = vreinterpretq_f64_u64(vorrq_u64(vandq_u64(xnib, mant_mask), one_exp));

            uint64x2_t gta = vcgtq_f64(ma, sqrt2);
            uint64x2_t gtb = vcgtq_f64(mb, sqrt2);
            ma = vbslq_f64(gta, vmulq_f64(ma, half), ma);
            mb = vbslq_f64(gtb, vmulq_f64(mb, half), mb);
            ea = vsubq_s64(ea, vreinterpretq_s64_u64(gta));
            eb = vsubq_s64(eb, vreinterpretq_s64_u64(gtb));

            float64x2_t ua = vdivq_f64(vsubq_f64(ma, one), vaddq_f64(ma, one));
            float64x2_t ub = vdivq_f64(vsubq_f64(mb, one), vaddq_f64(mb, one));
            float64x2_t eaf = vcvtq_f64_s64(ea);
            float64x2_t ebf = vcvtq_f64_s64(eb);

            float64x2_t u2a = vmulq_f64(ua, ua);
            float64x2_t u4a = vmulq_f64(u2a, u2a);
            float64x2_t u8a = vmulq_f64(u4a, u4a);
            float64x2_t p0a = vfmaq_f64(one, c3, u2a);
            float64x2_t p1a = vfmaq_f64(c5, c7, u2a);
            float64x2_t p2a = vfmaq_f64(c9, c11, u2a);
            float64x2_t p3a = vfmaq_f64(c13, c15, u2a);
            float64x2_t q0a = vfmaq_f64(p0a, p1a, u4a);
            float64x2_t q1a = vfmaq_f64(vfmaq_f64(p2a, p3a, u4a), c17, u8a);
            float64x2_t yla = vfmaq_f64(vmulq_f64(vaddq_f64(ua, ua), vfmaq_f64(q0a, q1a, u8a)), eaf, ln2);

            float64x2_t u2b = vmulq_f64(ub, ub);
            float64x2_t u4b = vmulq_f64(u2b, u2b);
            float64x2_t u8b = vmulq_f64(u4b, u4b);
            float64x2_t p0b = vfmaq_f64(one, c3, u2b);
            float64x2_t p1b = vfmaq_f64(c5, c7, u2b);
            float64x2_t p2b = vfmaq_f64(c9, c11, u2b);
            float64x2_t p3b = vfmaq_f64(c13, c15, u2b);
            float64x2_t q0b = vfmaq_f64(p0b, p1b, u4b);
            float64x2_t q1b = vfmaq_f64(vfmaq_f64(p2b, p3b, u4b), c17, u8b);
            float64x2_t ylb = vfmaq_f64(vmulq_f64(vaddq_f64(ub, ub), vfmaq_f64(q0b, q1b, u8b)), ebf, ln2);

            vst1q_f64(yp + k, yla);
            vst1q_f64(yp + k + 2, ylb);
            acc_log = vaddq_f64(vaddq_f64(acc_log, yla), ylb);
            vst1q_f64(ryl + k, vaddq_f64(vld1q_f64(ryl + k), yla));
            vst1q_f64(ryl + k + 2, vaddq_f64(vld1q_f64(ryl + k + 2), ylb));
        }

        if (k + 1 < tl) {
            float64x2_t v = vld1q_f64(kp + k);
            uint64x2_t bad = vorrq_u64(
                vceqq_u64(vandq_u64(vreinterpretq_u64_f64(v), exp_mask), exp_mask),
                vcltzq_f64(v)
            );
            if (__builtin_expect((vgetq_lane_u64(bad, 0) | vgetq_lane_u64(bad, 1)) != 0ULL, 0)) {
                return 7;
            }
            uint64x2_t isz = vceqq_f64(v, v_zero);
            zero_cnt -= (vgetq_lane_u64(isz, 0) + vgetq_lane_u64(isz, 1));

            float64x2_t yl = neon_log_f64x2(vaddq_f64(v, v_coff));
            vst1q_f64(yp + k, yl);
            acc_log = vaddq_f64(acc_log, yl);
            acc_kwh = vaddq_f64(acc_kwh, v);
            vst1q_f64(ryl + k, vaddq_f64(vld1q_f64(ryl + k), yl));
            vst1q_f64(ryk + k, vaddq_f64(vld1q_f64(ryk + k), v));
            k += 2;
        }
        double s_log = vaddvq_f64(acc_log);
        double s_kwh = vaddvq_f64(acc_kwh);
#else
        double s_log = 0.0, s_kwh = 0.0;
#endif
        for (; k < tl; k++) {
            double v = kp[k];
            if (!is_finite_f64(v) || v < 0.0) {
                return 7;
            }
            if (v == 0.0) zero_cnt++;
            double yl = scalar_estrin_log(v + c_off);
            yp[k] = yl;
            s_log += yl;
            s_kwh += v;
            ryl[k] += yl;
            ryk[k] += v;
        }
        S_i[(size_t)hh * 8 + 0] += s_log;
        S_i[(size_t)hh * 8 + 1] += s_kwh;
        total_y_log += s_log;
        total_kwh += s_kwh;
    }

    *zero_cnt_out = zero_cnt;
    *total_y_log_out = total_y_log;
    *total_kwh_out = total_kwh;
    return 0;
}

static __attribute__((noinline)) void stage3_pass2_4w(
    uint32_t R,
    size_t T_s,
    const SmtrRun *restrict runs,
    const uint8_t *restrict is_tou,
    const uint8_t *restrict t_hod,
    const double *restrict kwh,
    const double *restrict y_log,
    const double *restrict a,
    const double *restrict b_y_soa,
    const double *restrict Q_g,
    double *restrict h_log_all,
    double *restrict h_kwh_all,
    double *restrict xx_p_all,
    double *restrict xy_log_p_all,
    double *restrict xy_kwh_p_all,
    double *restrict diurnal_xx,
    double *restrict diurnal_xy_log,
    double *restrict diurnal_xy_kwh
) {
    for (uint32_t r = 0; r < R; r++) {
        uint32_t hh = runs[r].hh_id;
        int g = is_tou[hh];
        uint32_t ts = runs[r].t_start;
        uint32_t tl = runs[r].t_len;
        const double *restrict kp = kwh + runs[r].obs_offset;
        const double *restrict yp = y_log + runs[r].obs_offset;
        const double *restrict ai = a + (size_t)hh * 8;
        const double *restrict by0 = b_y_soa + 0 * T_s + ts;
        const double *restrict by1 = b_y_soa + 1 * T_s + ts;
        const double *restrict q0 = Q_g + (size_t)(g * 6 + 0) * T_s + ts;
        const double *restrict q1 = Q_g + (size_t)(g * 6 + 1) * T_s + ts;
        const double *restrict q2 = Q_g + (size_t)(g * 6 + 2) * T_s + ts;
        const double *restrict q3 = Q_g + (size_t)(g * 6 + 3) * T_s + ts;
        const double *restrict q4 = Q_g + (size_t)(g * 6 + 4) * T_s + ts;
        const double *restrict q5 = Q_g + (size_t)(g * 6 + 5) * T_s + ts;
        const uint8_t *restrict hod = t_hod + ts;
        double *restrict hli = h_log_all + (size_t)hh * 5;
        double *restrict hki = h_kwh_all + (size_t)hh * 5;
        double *restrict dxx = diurnal_xx + (size_t)hh * 48;
        double *restrict dxl = diurnal_xy_log + (size_t)hh * 48;
        double *restrict dxk = diurnal_xy_kwh + (size_t)hh * 48;
        uint32_t k = 0;

#if defined(__aarch64__)
        float64x2_t va0 = vdupq_n_f64(ai[0]), va1 = vdupq_n_f64(ai[1]);
        float64x2_t va2 = vdupq_n_f64(ai[2]), va3 = vdupq_n_f64(ai[3]);
        float64x2_t va4 = vdupq_n_f64(ai[4]), va5 = vdupq_n_f64(ai[5]);
        float64x2_t va6 = vdupq_n_f64(ai[6]), va7 = vdupq_n_f64(ai[7]);

        float64x2_t hl0 = vdupq_n_f64(0), hl1 = vdupq_n_f64(0), hl2 = vdupq_n_f64(0), hl3 = vdupq_n_f64(0), hl4 = vdupq_n_f64(0);
        float64x2_t hk0 = vdupq_n_f64(0), hk1 = vdupq_n_f64(0), hk2 = vdupq_n_f64(0), hk3 = vdupq_n_f64(0), hk4 = vdupq_n_f64(0);
        float64x2_t vxxp = vdupq_n_f64(0), vxylp = vdupq_n_f64(0), vxykp = vdupq_n_f64(0);

        /* 4-wide paired-load Pass 2 with single 32-bit load for 4 consecutive t_hod bytes */
        for (; k + 3 < tl; k += 4) {
            float64x2_t ytl_a = vsubq_f64(vsubq_f64(vld1q_f64(yp + k), va0), vld1q_f64(by0 + k));
            float64x2_t ytl_b = vsubq_f64(vsubq_f64(vld1q_f64(yp + k + 2), va0), vld1q_f64(by0 + k + 2));
            float64x2_t ytk_a = vsubq_f64(vsubq_f64(vld1q_f64(kp + k), va1), vld1q_f64(by1 + k));
            float64x2_t ytk_b = vsubq_f64(vsubq_f64(vld1q_f64(kp + k + 2), va1), vld1q_f64(by1 + k + 2));

            float64x2_t x0a = vsubq_f64(vld1q_f64(q0 + k), va2);
            float64x2_t x0b = vsubq_f64(vld1q_f64(q0 + k + 2), va2);
            hl0 = vfmaq_f64(hl0, x0a, ytl_a); hl0 = vfmaq_f64(hl0, x0b, ytl_b);
            hk0 = vfmaq_f64(hk0, x0a, ytk_a); hk0 = vfmaq_f64(hk0, x0b, ytk_b);

            float64x2_t x1a = vsubq_f64(vld1q_f64(q1 + k), va3);
            float64x2_t x1b = vsubq_f64(vld1q_f64(q1 + k + 2), va3);
            hl1 = vfmaq_f64(hl1, x1a, ytl_a); hl1 = vfmaq_f64(hl1, x1b, ytl_b);
            hk1 = vfmaq_f64(hk1, x1a, ytk_a); hk1 = vfmaq_f64(hk1, x1b, ytk_b);

            float64x2_t x2a = vsubq_f64(vld1q_f64(q2 + k), va4);
            float64x2_t x2b = vsubq_f64(vld1q_f64(q2 + k + 2), va4);
            hl2 = vfmaq_f64(hl2, x2a, ytl_a); hl2 = vfmaq_f64(hl2, x2b, ytl_b);
            hk2 = vfmaq_f64(hk2, x2a, ytk_a); hk2 = vfmaq_f64(hk2, x2b, ytk_b);

            float64x2_t x3a = vsubq_f64(vld1q_f64(q3 + k), va5);
            float64x2_t x3b = vsubq_f64(vld1q_f64(q3 + k + 2), va5);
            hl3 = vfmaq_f64(hl3, x3a, ytl_a); hl3 = vfmaq_f64(hl3, x3b, ytl_b);
            hk3 = vfmaq_f64(hk3, x3a, ytk_a); hk3 = vfmaq_f64(hk3, x3b, ytk_b);

            float64x2_t x4a = vsubq_f64(vld1q_f64(q4 + k), va6);
            float64x2_t x4b = vsubq_f64(vld1q_f64(q4 + k + 2), va6);
            hl4 = vfmaq_f64(hl4, x4a, ytl_a); hl4 = vfmaq_f64(hl4, x4b, ytl_b);
            hk4 = vfmaq_f64(hk4, x4a, ytk_a); hk4 = vfmaq_f64(hk4, x4b, ytk_b);

            float64x2_t xpa = vsubq_f64(vld1q_f64(q5 + k), va7);
            float64x2_t xpb = vsubq_f64(vld1q_f64(q5 + k + 2), va7);
            float64x2_t px_a = vmulq_f64(xpa, xpa);
            float64x2_t pl_a = vmulq_f64(xpa, ytl_a);
            float64x2_t pk_a = vmulq_f64(xpa, ytk_a);
            float64x2_t px_b = vmulq_f64(xpb, xpb);
            float64x2_t pl_b = vmulq_f64(xpb, ytl_b);
            float64x2_t pk_b = vmulq_f64(xpb, ytk_b);

            vxxp = vaddq_f64(vaddq_f64(vxxp, px_a), px_b);
            vxylp = vaddq_f64(vaddq_f64(vxylp, pl_a), pl_b);
            vxykp = vaddq_f64(vaddq_f64(vxykp, pk_a), pk_b);

            uint32_t h4;
            memcpy(&h4, hod + k, sizeof(h4));
            uint32_t h0 = h4 & 0xFFu;
            uint32_t h1 = (h4 >> 8) & 0xFFu;
            uint32_t h2 = (h4 >> 16) & 0xFFu;
            uint32_t h3 = h4 >> 24;
            dxx[h0] += vgetq_lane_f64(px_a, 0); dxl[h0] += vgetq_lane_f64(pl_a, 0); dxk[h0] += vgetq_lane_f64(pk_a, 0);
            dxx[h1] += vgetq_lane_f64(px_a, 1); dxl[h1] += vgetq_lane_f64(pl_a, 1); dxk[h1] += vgetq_lane_f64(pk_a, 1);
            dxx[h2] += vgetq_lane_f64(px_b, 0); dxl[h2] += vgetq_lane_f64(pl_b, 0); dxk[h2] += vgetq_lane_f64(pk_b, 0);
            dxx[h3] += vgetq_lane_f64(px_b, 1); dxl[h3] += vgetq_lane_f64(pl_b, 1); dxk[h3] += vgetq_lane_f64(pk_b, 1);
        }

        if (k + 1 < tl) {
            float64x2_t ytl = vsubq_f64(vsubq_f64(vld1q_f64(yp + k), va0), vld1q_f64(by0 + k));
            float64x2_t ytk = vsubq_f64(vsubq_f64(vld1q_f64(kp + k), va1), vld1q_f64(by1 + k));

            float64x2_t x0 = vsubq_f64(vld1q_f64(q0 + k), va2);
            float64x2_t x1 = vsubq_f64(vld1q_f64(q1 + k), va3);
            float64x2_t x2 = vsubq_f64(vld1q_f64(q2 + k), va4);
            float64x2_t x3 = vsubq_f64(vld1q_f64(q3 + k), va5);
            float64x2_t x4 = vsubq_f64(vld1q_f64(q4 + k), va6);
            float64x2_t xp = vsubq_f64(vld1q_f64(q5 + k), va7);

            hl0 = vfmaq_f64(hl0, x0, ytl); hl1 = vfmaq_f64(hl1, x1, ytl); hl2 = vfmaq_f64(hl2, x2, ytl);
            hl3 = vfmaq_f64(hl3, x3, ytl); hl4 = vfmaq_f64(hl4, x4, ytl);
            hk0 = vfmaq_f64(hk0, x0, ytk); hk1 = vfmaq_f64(hk1, x1, ytk); hk2 = vfmaq_f64(hk2, x2, ytk);
            hk3 = vfmaq_f64(hk3, x3, ytk); hk4 = vfmaq_f64(hk4, x4, ytk);

            float64x2_t px = vmulq_f64(xp, xp);
            float64x2_t pl = vmulq_f64(xp, ytl);
            float64x2_t pk = vmulq_f64(xp, ytk);
            vxxp = vaddq_f64(vxxp, px);
            vxylp = vaddq_f64(vxylp, pl);
            vxykp = vaddq_f64(vxykp, pk);

            uint8_t h0 = hod[k], h1 = hod[k + 1];
            dxx[h0] += vgetq_lane_f64(px, 0); dxl[h0] += vgetq_lane_f64(pl, 0); dxk[h0] += vgetq_lane_f64(pk, 0);
            dxx[h1] += vgetq_lane_f64(px, 1); dxl[h1] += vgetq_lane_f64(pl, 1); dxk[h1] += vgetq_lane_f64(pk, 1);
            k += 2;
        }
        hli[0] += vaddvq_f64(hl0); hli[1] += vaddvq_f64(hl1); hli[2] += vaddvq_f64(hl2);
        hli[3] += vaddvq_f64(hl3); hli[4] += vaddvq_f64(hl4);
        hki[0] += vaddvq_f64(hk0); hki[1] += vaddvq_f64(hk1); hki[2] += vaddvq_f64(hk2);
        hki[3] += vaddvq_f64(hk3); hki[4] += vaddvq_f64(hk4);
        xx_p_all[hh] += vaddvq_f64(vxxp);
        xy_log_p_all[hh] += vaddvq_f64(vxylp);
        xy_kwh_p_all[hh] += vaddvq_f64(vxykp);
#endif
        for (; k < tl; k++) {
            double ytl = yp[k] - ai[0] - by0[k];
            double ytk = kp[k] - ai[1] - by1[k];
            double x0 = q0[k] - ai[2], x1 = q1[k] - ai[3], x2 = q2[k] - ai[4];
            double x3 = q3[k] - ai[5], x4 = q4[k] - ai[6], xp = q5[k] - ai[7];
            hli[0] += x0 * ytl; hli[1] += x1 * ytl; hli[2] += x2 * ytl; hli[3] += x3 * ytl; hli[4] += x4 * ytl;
            hki[0] += x0 * ytk; hki[1] += x1 * ytk; hki[2] += x2 * ytk; hki[3] += x3 * ytk; hki[4] += x4 * ytk;
            double px = xp * xp, pl = xp * ytl, pk = xp * ytk;
            xx_p_all[hh] += px; xy_log_p_all[hh] += pl; xy_kwh_p_all[hh] += pk;
            uint8_t h = hod[k];
            dxx[h] += px; dxl[h] += pl; dxk[h] += pk;
        }
    }
}

static int invert_5x5(const double A[25], double inv[25]) {
    double M[5][10];
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j < 5; j++) {
            M[i][j] = A[i * 5 + j];
            M[i][5 + j] = (i == j) ? 1.0 : 0.0;
        }
    }
    for (int col = 0; col < 5; col++) {
        int piv = col;
        double best = fabs(M[col][col]);
        for (int r = col + 1; r < 5; r++) {
            double v = fabs(M[r][col]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (!(best > 1e-12) || !is_finite_f64(best)) return 0;
        if (piv != col) {
            for (int j = 0; j < 10; j++) {
                double tmp = M[col][j];
                M[col][j] = M[piv][j];
                M[piv][j] = tmp;
            }
        }
        double diag = 1.0 / M[col][col];
        for (int j = 0; j < 10; j++) M[col][j] *= diag;
        for (int r = 0; r < 5; r++) {
            if (r == col) continue;
            double f = M[r][col];
            for (int j = 0; j < 10; j++) M[r][j] -= f * M[col][j];
        }
    }
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j < 5; j++) {
            inv[i * 5 + j] = M[i][5 + j];
            if (!is_finite_f64(inv[i * 5 + j])) return 0;
        }
    }
    return 1;
}

static const int SYM5_IDX[5][5] = {
    {0, 1, 2, 3, 4},
    {1, 5, 6, 7, 8},
    {2, 6, 9, 10, 11},
    {3, 7, 10, 12, 13},
    {4, 8, 11, 13, 14},
};

static const int SYM5_J[15] = {0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 4};
static const int SYM5_K[15] = {0, 1, 2, 3, 4, 1, 2, 3, 4, 2, 3, 4, 3, 4, 4};

static const double CONTRASTS[4][5] = {
    {1.0, -1.0, 0.0, 0.0, 0.0},
    {0.0, -1.0, 1.0, 0.0, 0.0},
    {0.0, 0.0, 0.0, 1.0, 0.0},
    {0.0, 0.0, 0.0, 0.0, 1.0},
};

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <input.bin> <output.bin>\n", argv[0]);
        return 1;
    }

    int in_fd = open(argv[1], O_RDONLY);
    if (in_fd < 0) return 2;
    struct stat st_in;
    if (fstat(in_fd, &st_in) != 0 || !S_ISREG(st_in.st_mode)) {
        close(in_fd);
        return 2;
    }
    if (st_in.st_size < (off_t)sizeof(SmtrHeader) || (uint64_t)st_in.st_size > MAX_FILE_BYTES) {
        close(in_fd);
        return 2;
    }
    size_t file_size = (size_t)st_in.st_size;
    uint8_t *raw = (uint8_t *)malloc(file_size + 64);
    if (!raw) {
        close(in_fd);
        return 6;
    }
    size_t got = 0;
    while (got < file_size) {
        size_t chunk = file_size - got;
        if (chunk > 0x40000000ULL) chunk = 0x40000000ULL;
        ssize_t n = read(in_fd, raw + got, chunk);
        if (n <= 0) {
            close(in_fd);
            free(raw);
            return 2;
        }
        got += (size_t)n;
    }
    /* Keep in_fd open until AFTER output fstat alias check + write + close(out_fd)! */

    SmtrHeader hdr;
    memcpy(&hdr, raw, sizeof(hdr));
    if (hdr.magic != SMTR_MAGIC || hdr.version != 1) {
        free(raw);
        return 3;
    }
    uint32_t G = hdr.G, T = hdr.T, R = hdr.R, B = hdr.B, max_map = hdr.max_map_iters;
    uint64_t N = hdr.N;
    if (G < 4 || G > 16384 || T < 48 || T > 65536 || R < G || R > 2000000 ||
        B < 1 || B > 10000 || max_map < 1 || max_map > 200 || N < (uint64_t)G + T + 16) {
        free(raw);
        return 3;
    }
    if (!is_finite_f64(hdr.log_offset_c) || !(hdr.log_offset_c > 0.0)) {
        free(raw);
        return 7;
    }

    size_t g_pad = (G + 7u) & ~7u;
    size_t t_pad = (T + 7u) & ~7u;
    size_t expected = 64 + g_pad + 2 * t_pad + 8ULL * T + 16ULL * R + 8ULL * N;
    if (expected != file_size) {
        free(raw);
        return 3;
    }

    const uint8_t *is_tou = raw + 64;
    const uint8_t *t_code = is_tou + g_pad;
    const uint8_t *t_hod = t_code + t_pad;
    const double *t_dlnp = (const double *)(t_hod + t_pad);
    const SmtrRun *runs = (const SmtrRun *)(t_dlnp + T);
    const double *kwh = (const double *)(runs + R);

    uint32_t g_tou = 0, g_std = 0;
    for (uint32_t i = 0; i < G; i++) {
        if (is_tou[i] > 1) {
            free(raw);
            return 3;
        }
        g_tou += is_tou[i];
        g_std += (1u - is_tou[i]);
    }
    if (g_tou < 2 || g_std < 2) {
        free(raw);
        return 3;
    }
    for (uint32_t t = 0; t < T; t++) {
        if (t_code[t] > 5 || t_hod[t] >= 48) {
            free(raw);
            return 3;
        }
        if (!is_finite_f64(t_dlnp[t])) {
            free(raw);
            return 7;
        }
    }

    uint32_t *hh_seen = (uint32_t *)calloc(G, sizeof(uint32_t));
    if (!hh_seen) {
        free(raw);
        return 6;
    }
    uint64_t obs_cursor = 0;
    uint32_t prev_hh = 0, prev_end = 0;
    for (uint32_t r = 0; r < R; r++) {
        uint32_t hh = runs[r].hh_id;
        uint32_t ts = runs[r].t_start;
        uint32_t tl = runs[r].t_len;
        if (hh >= G || tl == 0 || ts + tl > T || runs[r].obs_offset != obs_cursor) {
            free(hh_seen);
            free(raw);
            return 3;
        }
        if (r > 0 && (hh < prev_hh || (hh == prev_hh && ts < prev_end))) {
            free(hh_seen);
            free(raw);
            return 3;
        }
        hh_seen[hh] = 1;
        prev_hh = hh;
        prev_end = ts + tl;
        obs_cursor += tl;
    }
    if (obs_cursor != N) {
        free(hh_seen);
        free(raw);
        return 3;
    }
    for (uint32_t i = 0; i < G; i++) {
        if (!hh_seen[i]) {
            free(hh_seen);
            free(raw);
            return 3;
        }
    }
    free(hh_seen);

    size_t T_s = ((size_t)T + 1u) & ~1u;
    size_t G_s = ((size_t)G + 1u) & ~1u;
    double *y_log = (double *)malloc(sizeof(double) * (N + 2));
    double *Z_t = (double *)calloc(6ULL * T_s, sizeof(double));
    double *n_i = (double *)calloc(G, sizeof(double));
    double *inv_n = (double *)calloc(G, sizeof(double));
    int64_t *diff_cnt = (int64_t *)calloc((size_t)T + 1, sizeof(int64_t));
    int64_t *diff_tou = (int64_t *)calloc((size_t)T + 1, sizeof(int64_t));
    double *m_t = (double *)calloc(T, sizeof(double));
    double *inv_m = (double *)calloc(T, sizeof(double));
    double *S_i = (double *)calloc(8ULL * G, sizeof(double));
    double *R_t = (double *)calloc(8ULL * T, sizeof(double));
    double *R_y_log = (double *)calloc(T_s, sizeof(double));
    double *R_y_kwh = (double *)calloc(T_s, sizeof(double));
    double *a = (double *)calloc(8ULL * G, sizeof(double));
    double *b = (double *)calloc(8ULL * T, sizeof(double));
    double *diff_t = (double *)calloc(8ULL * ((size_t)T + 1), sizeof(double));
    double *Pb = (double *)calloc(8ULL * ((size_t)T + 1), sizeof(double));
    double *A_b = (double *)calloc(8ULL * G, sizeof(double));
    double *b_y_soa = (double *)calloc(2ULL * T_s, sizeof(double));
    double *Q_g = (double *)calloc(2ULL * 6ULL * T_s, sizeof(double));
    double *P_Q = (double *)calloc(2ULL * 5ULL * ((size_t)T + 1), sizeof(double));
    double *P_QQ = (double *)calloc(2ULL * 15ULL * ((size_t)T + 1), sizeof(double));
    double *G_all = (double *)calloc(15ULL * G, sizeof(double));
    double *h_log_all = (double *)calloc(5ULL * G, sizeof(double));
    double *h_kwh_all = (double *)calloc(5ULL * G, sizeof(double));
    double *xx_p_all = (double *)calloc(G, sizeof(double));
    double *xy_log_p_all = (double *)calloc(G, sizeof(double));
    double *xy_kwh_p_all = (double *)calloc(G, sizeof(double));
    double *diurnal_xx = (double *)calloc(48ULL * G, sizeof(double));
    double *diurnal_xy_log = (double *)calloc(48ULL * G, sizeof(double));
    double *diurnal_xy_kwh = (double *)calloc(48ULL * G, sizeof(double));
    double *w_buf = (double *)calloc(G_s, sizeof(double));
    double *s0_soa = (double *)calloc(8ULL * 5ULL * G_s, sizeof(double));
    double *u_soa = (double *)calloc(8ULL * 5ULL * G_s, sizeof(double));
    double *a_wcb = (double *)calloc(10ULL * G_s, sizeof(double));
    double *u_m2 = (double *)calloc(G_s, sizeof(double));
    double *sum_Q_i = (double *)calloc(5ULL * G, sizeof(double));

    if (!y_log || !Z_t || !n_i || !inv_n || !diff_cnt || !diff_tou || !m_t || !inv_m ||
        !S_i || !R_t || !R_y_log || !R_y_kwh || !a || !b || !diff_t || !Pb || !A_b ||
        !b_y_soa || !Q_g || !P_Q || !P_QQ || !G_all || !h_log_all || !h_kwh_all ||
        !xx_p_all || !xy_log_p_all || !xy_kwh_p_all || !diurnal_xx || !diurnal_xy_log ||
        !diurnal_xy_kwh || !w_buf || !s0_soa || !u_soa || !a_wcb || !u_m2 || !sum_Q_i) {
        close(in_fd);
        free(raw);
        return 6;
    }

    /* Pre-touch scratch & output pages symmetrically outside the timed compute region */
    pretouch_pages(y_log, sizeof(double) * (N + 2));
    pretouch_pages(Z_t, sizeof(double) * 6ULL * T_s);
    pretouch_pages(S_i, sizeof(double) * 8ULL * G);
    pretouch_pages(R_t, sizeof(double) * 8ULL * T);
    pretouch_pages(R_y_log, sizeof(double) * T_s);
    pretouch_pages(R_y_kwh, sizeof(double) * T_s);
    pretouch_pages(a, sizeof(double) * 8ULL * G);
    pretouch_pages(b, sizeof(double) * 8ULL * T);
    pretouch_pages(diff_t, sizeof(double) * 8ULL * ((size_t)T + 1));
    pretouch_pages(Pb, sizeof(double) * 8ULL * ((size_t)T + 1));
    pretouch_pages(A_b, sizeof(double) * 8ULL * G);
    pretouch_pages(b_y_soa, sizeof(double) * 2ULL * T_s);
    pretouch_pages(Q_g, sizeof(double) * 2ULL * 6ULL * T_s);
    pretouch_pages(P_Q, sizeof(double) * 2ULL * 5ULL * ((size_t)T + 1));
    pretouch_pages(P_QQ, sizeof(double) * 2ULL * 15ULL * ((size_t)T + 1));
    pretouch_pages(G_all, sizeof(double) * 15ULL * G);
    pretouch_pages(h_log_all, sizeof(double) * 5ULL * G);
    pretouch_pages(h_kwh_all, sizeof(double) * 5ULL * G);
    pretouch_pages(diurnal_xx, sizeof(double) * 48ULL * G);
    pretouch_pages(diurnal_xy_log, sizeof(double) * 48ULL * G);
    pretouch_pages(diurnal_xy_kwh, sizeof(double) * 48ULL * G);
    pretouch_pages(s0_soa, sizeof(double) * 8ULL * 5ULL * G_s);
    pretouch_pages(u_soa, sizeof(double) * 8ULL * 5ULL * G_s);
    pretouch_pages(a_wcb, sizeof(double) * 10ULL * G_s);
    pretouch_pages(sum_Q_i, sizeof(double) * 5ULL * G);

    uint64_t t_start_ticks = read_ticks();
    uint64_t freq_hz = read_cntfrq();
    double c_off = hdr.log_offset_c;

    /* ---------------- Stage 1: Streaming Pass 1 (NEON .2d) ---------------- */
    for (uint32_t t = 0; t < T; t++) {
        uint8_t tc = t_code[t];
        Z_t[0 * T_s + t] = (tc == 2) ? 1.0 : 0.0;
        Z_t[1 * T_s + t] = (tc == 1) ? 1.0 : 0.0;
        Z_t[2 * T_s + t] = (tc == 3) ? 1.0 : 0.0;
        Z_t[3 * T_s + t] = (tc == 4) ? 1.0 : 0.0;
        Z_t[4 * T_s + t] = (tc == 5) ? 1.0 : 0.0;
        Z_t[5 * T_s + t] = t_dlnp[t];
    }

    for (uint32_t r = 0; r < R; r++) {
        uint32_t hh = runs[r].hh_id;
        uint32_t ts = runs[r].t_start;
        uint32_t te = ts + runs[r].t_len;
        n_i[hh] += (double)runs[r].t_len;
        diff_cnt[ts] += 1;
        diff_cnt[te] -= 1;
        if (is_tou[hh]) {
            diff_tou[ts] += 1;
            diff_tou[te] -= 1;
        }
    }
    int64_t acc_cnt = 0, acc_tou = 0;
    uint32_t T_active = 0;
    for (uint32_t t = 0; t < T; t++) {
        acc_cnt += diff_cnt[t];
        acc_tou += diff_tou[t];
        m_t[t] = (double)acc_cnt;
        if (acc_cnt > 0) {
            inv_m[t] = 1.0 / (double)acc_cnt;
            T_active++;
        }
        double mt = (double)acc_tou;
        for (int k = 0; k < 6; k++) R_t[(size_t)t * 8 + 2 + k] = mt * Z_t[(size_t)k * T_s + t];
    }
    for (uint32_t i = 0; i < G; i++) inv_n[i] = 1.0 / n_i[i];

    for (uint32_t t = 0; t < T; t++) {
        for (int k = 0; k < 6; k++) {
            Pb[(size_t)(t + 1) * 8 + 2 + k] = Pb[(size_t)t * 8 + 2 + k] + Z_t[(size_t)k * T_s + t];
        }
    }
    for (uint32_t r = 0; r < R; r++) {
        uint32_t hh = runs[r].hh_id;
        if (!is_tou[hh]) continue;
        uint32_t ts = runs[r].t_start;
        uint32_t te = ts + runs[r].t_len;
        for (int k = 0; k < 6; k++) {
            S_i[(size_t)hh * 8 + 2 + k] += Pb[(size_t)te * 8 + 2 + k] - Pb[(size_t)ts * 8 + 2 + k];
        }
    }

    double sum_kwh_hod[48] = {0};
    uint64_t cnt_hod[48] = {0};
    uint64_t zero_cnt = 0;
    double total_kwh = 0.0, total_y_log = 0.0;

    int p1_rc = stage1_pass1_4w(R, c_off, runs, kwh, y_log, R_y_log, R_y_kwh, S_i,
                                &zero_cnt, &total_y_log, &total_kwh);
    if (p1_rc != 0) {
        (void)close(in_fd);
        return p1_rc;
    }
    for (uint32_t t = 0; t < T; t++) {
        R_t[(size_t)t * 8 + 0] = R_y_log[t];
        R_t[(size_t)t * 8 + 1] = R_y_kwh[t];
        uint8_t h = t_hod[t];
        sum_kwh_hod[h] += R_y_kwh[t];
        cnt_hod[h] += (uint64_t)m_t[t];
    }

    /* ---------------- Stage 2: Exact Run-MAP TWFE (4x NEON .2d) ---------------- */
    double map_final_max_da = 0.0;
    double shift[8] = {0};
    for (uint32_t it = 0; it < max_map; it++) {
        memset(diff_t, 0, sizeof(double) * 8ULL * ((size_t)T + 1));
        for (uint32_t r = 0; r < R; r++) {
            const double *ah = a + (size_t)runs[r].hh_id * 8;
            double *ds = diff_t + (size_t)runs[r].t_start * 8;
            double *de = diff_t + (size_t)(runs[r].t_start + runs[r].t_len) * 8;
#if defined(__aarch64__)
            for (int c = 0; c < 8; c += 2) {
                float64x2_t va = vld1q_f64(ah + c);
                vst1q_f64(ds + c, vaddq_f64(vld1q_f64(ds + c), va));
                vst1q_f64(de + c, vsubq_f64(vld1q_f64(de + c), va));
            }
#else
            for (int c = 0; c < 8; c++) { ds[c] += ah[c]; de[c] -= ah[c]; }
#endif
        }
#if defined(__aarch64__)
        float64x2_t acc0 = vdupq_n_f64(0), acc1 = vdupq_n_f64(0), acc2 = vdupq_n_f64(0), acc3 = vdupq_n_f64(0);
        float64x2_t pb0 = vdupq_n_f64(0), pb1 = vdupq_n_f64(0), pb2 = vdupq_n_f64(0), pb3 = vdupq_n_f64(0);
        vst1q_f64(Pb + 0, pb0); vst1q_f64(Pb + 2, pb1); vst1q_f64(Pb + 4, pb2); vst1q_f64(Pb + 6, pb3);
        for (uint32_t t = 0; t < T; t++) {
            float64x2_t vim = vdupq_n_f64(inv_m[t]);
            const double *dt = diff_t + (size_t)t * 8;
            const double *rt = R_t + (size_t)t * 8;
            double *bt = b + (size_t)t * 8;
            double *pn = Pb + (size_t)(t + 1) * 8;
            acc0 = vaddq_f64(acc0, vld1q_f64(dt + 0)); acc1 = vaddq_f64(acc1, vld1q_f64(dt + 2));
            acc2 = vaddq_f64(acc2, vld1q_f64(dt + 4)); acc3 = vaddq_f64(acc3, vld1q_f64(dt + 6));
            float64x2_t b0 = vmulq_f64(vim, vsubq_f64(vld1q_f64(rt + 0), acc0));
            float64x2_t b1 = vmulq_f64(vim, vsubq_f64(vld1q_f64(rt + 2), acc1));
            float64x2_t b2 = vmulq_f64(vim, vsubq_f64(vld1q_f64(rt + 4), acc2));
            float64x2_t b3 = vmulq_f64(vim, vsubq_f64(vld1q_f64(rt + 6), acc3));
            vst1q_f64(bt + 0, b0); vst1q_f64(bt + 2, b1); vst1q_f64(bt + 4, b2); vst1q_f64(bt + 6, b3);
            pb0 = vaddq_f64(pb0, b0); pb1 = vaddq_f64(pb1, b1); pb2 = vaddq_f64(pb2, b2); pb3 = vaddq_f64(pb3, b3);
            vst1q_f64(pn + 0, pb0); vst1q_f64(pn + 2, pb1); vst1q_f64(pn + 4, pb2); vst1q_f64(pn + 6, pb3);
        }
#else
        double acc[8] = {0};
        for (int c = 0; c < 8; c++) Pb[c] = 0.0;
        for (uint32_t t = 0; t < T; t++) {
            double im = inv_m[t];
            for (int c = 0; c < 8; c++) {
                acc[c] += diff_t[(size_t)t * 8 + c];
                double bv = im * (R_t[(size_t)t * 8 + c] - acc[c]);
                b[(size_t)t * 8 + c] = bv;
                Pb[(size_t)(t + 1) * 8 + c] = Pb[(size_t)t * 8 + c] + bv;
            }
        }
#endif
        memset(A_b, 0, sizeof(double) * 8ULL * G);
        for (uint32_t r = 0; r < R; r++) {
            double *ab = A_b + (size_t)runs[r].hh_id * 8;
            const double *ps = Pb + (size_t)runs[r].t_start * 8;
            const double *pe = Pb + (size_t)(runs[r].t_start + runs[r].t_len) * 8;
#if defined(__aarch64__)
            for (int c = 0; c < 8; c += 2) {
                vst1q_f64(ab + c, vaddq_f64(vld1q_f64(ab + c), vsubq_f64(vld1q_f64(pe + c), vld1q_f64(ps + c))));
            }
#else
            for (int c = 0; c < 8; c++) ab[c] += pe[c] - ps[c];
#endif
        }
        for (int c = 0; c < 8; c++) shift[c] = inv_n[0] * (S_i[c] - A_b[c]);
        double max_da = 0.0;
        for (uint32_t i = 0; i < G; i++) {
            double in_v = inv_n[i];
            double *ai = a + (size_t)i * 8;
            const double *si = S_i + (size_t)i * 8;
            const double *ab = A_b + (size_t)i * 8;
            for (int c = 0; c < 8; c++) {
                double nv = in_v * (si[c] - ab[c]) - shift[c];
                double da = fabs(nv - ai[c]);
                if (da > max_da) max_da = da;
                ai[c] = nv;
            }
        }
        map_final_max_da = max_da;
    }
#if defined(__aarch64__)
    {
        float64x2_t sh0 = vld1q_f64(shift + 0), sh1 = vld1q_f64(shift + 2);
        float64x2_t sh2 = vld1q_f64(shift + 4), sh3 = vld1q_f64(shift + 6);
        for (uint32_t t = 0; t < T; t++) {
            if (m_t[t] > 0.0) {
                double *bt = b + (size_t)t * 8;
                vst1q_f64(bt + 0, vaddq_f64(vld1q_f64(bt + 0), sh0));
                vst1q_f64(bt + 2, vaddq_f64(vld1q_f64(bt + 2), sh1));
                vst1q_f64(bt + 4, vaddq_f64(vld1q_f64(bt + 4), sh2));
                vst1q_f64(bt + 6, vaddq_f64(vld1q_f64(bt + 6), sh3));
            }
        }
    }
#else
    for (uint32_t t = 0; t < T; t++) {
        if (m_t[t] > 0.0) {
            for (int c = 0; c < 8; c++) b[(size_t)t * 8 + c] += shift[c];
        }
    }
#endif

    for (uint32_t t = 0; t < T; t++) {
        b_y_soa[0 * T_s + t] = b[(size_t)t * 8 + 0];
        b_y_soa[1 * T_s + t] = b[(size_t)t * 8 + 1];
        for (int k = 0; k < 6; k++) {
            double bk = b[(size_t)t * 8 + 2 + k];
            Q_g[(0 * 6 + k) * T_s + t] = -bk;
            Q_g[(1 * 6 + k) * T_s + t] = Z_t[(size_t)k * T_s + t] - bk;
        }
    }

    size_t Tp1 = (size_t)T + 1;
    for (int g = 0; g < 2; g++) {
        for (uint32_t t = 0; t < T; t++) {
            double qv[5];
            for (int j = 0; j < 5; j++) {
                qv[j] = Q_g[(g * 6 + j) * T_s + t];
                P_Q[(g * 5 + j) * Tp1 + t + 1] = P_Q[(g * 5 + j) * Tp1 + t] + qv[j];
            }
            for (int p = 0; p < 15; p++) {
                P_QQ[(g * 15 + p) * Tp1 + t + 1] =
                    P_QQ[(g * 15 + p) * Tp1 + t] + qv[SYM5_J[p]] * qv[SYM5_K[p]];
            }
        }
    }
    for (uint32_t r = 0; r < R; r++) {
        uint32_t hh = runs[r].hh_id;
        int g = is_tou[hh];
        uint32_t ts = runs[r].t_start;
        uint32_t te = ts + runs[r].t_len;
        double *Gi = G_all + (size_t)hh * 15;
        double *sqi = sum_Q_i + (size_t)hh * 5;
        for (int j = 0; j < 5; j++) sqi[j] += P_Q[(g * 5 + j) * Tp1 + te] - P_Q[(g * 5 + j) * Tp1 + ts];
        for (int p = 0; p < 15; p++) Gi[p] += P_QQ[(g * 15 + p) * Tp1 + te] - P_QQ[(g * 15 + p) * Tp1 + ts];
    }
    for (uint32_t i = 0; i < G; i++) {
        double *Gi = G_all + (size_t)i * 15;
        const double *sqi = sum_Q_i + (size_t)i * 5;
        const double *ai = a + (size_t)i * 8 + 2;
        double ni = n_i[i];
        for (int p = 0; p < 15; p++) {
            int j = SYM5_J[p], k = SYM5_K[p];
            Gi[p] = Gi[p] - ai[j] * sqi[k] - ai[k] * sqi[j] + ni * ai[j] * ai[k];
        }
    }

    /* ---------------- Stage 3: Zero-Spill Streaming Pass 2 (4-Wide NEON .2d) ---------------- */
    stage3_pass2_4w(R, T_s, runs, is_tou, t_hod, kwh, y_log, a, b_y_soa, Q_g,
                    h_log_all, h_kwh_all, xx_p_all, xy_log_p_all, xy_kwh_p_all,
                    diurnal_xx, diurnal_xy_log, diurnal_xy_kwh);

    /* ---------------- Stage 4: OLS + Liang-Zeger CR1 Sandwich SEs ---------------- */
    double XtX[25] = {0}, XtX_inv[25] = {0};
    double Xty_log[5] = {0}, Xty_kwh[5] = {0};
    double XX_p = 0.0, XY_log_p = 0.0, XY_kwh_p = 0.0;
    for (uint32_t i = 0; i < G; i++) {
        const double *Gi = G_all + (size_t)i * 15;
        for (int j = 0; j < 5; j++) {
            Xty_log[j] += h_log_all[(size_t)i * 5 + j];
            Xty_kwh[j] += h_kwh_all[(size_t)i * 5 + j];
            for (int k = 0; k < 5; k++) XtX[j * 5 + k] += Gi[SYM5_IDX[j][k]];
        }
        XX_p += xx_p_all[i];
        XY_log_p += xy_log_p_all[i];
        XY_kwh_p += xy_kwh_p_all[i];
    }
    if (!invert_5x5(XtX, XtX_inv) || !(XX_p > 1e-12)) return 3;
    if (N <= (uint64_t)G + T_active + 4) return 3;

    double dof_m1 = ((double)G / (double)(G - 1)) * ((double)(N - 1) / (double)(N - G - T_active - 4));
    double dof_m2 = ((double)G / (double)(G - 1)) * ((double)(N - 1) / (double)(N - G - T_active));

    double beta_log[5], se_log[5], t_log[5], V_log[25], c_log[4], cse_log[4], ct_log[4];
    double beta_kwh[5], se_kwh[5], t_kwh[5], V_kwh[25], c_kwh[4], cse_kwh[4], ct_kwh[4];

    for (int model = 0; model < 2; model++) {
        const double *Xty = (model == 0) ? Xty_log : Xty_kwh;
        const double *h_all = (model == 0) ? h_log_all : h_kwh_all;
        double *beta = (model == 0) ? beta_log : beta_kwh;
        double *se = (model == 0) ? se_log : se_kwh;
        double *ts = (model == 0) ? t_log : t_kwh;
        double *V = (model == 0) ? V_log : V_kwh;
        double *ce = (model == 0) ? c_log : c_kwh;
        double *cse = (model == 0) ? cse_log : cse_kwh;
        double *ct = (model == 0) ? ct_log : ct_kwh;

        for (int j = 0; j < 5; j++) {
            double s = 0.0;
            for (int k = 0; k < 5; k++) s += XtX_inv[j * 5 + k] * Xty[k];
            beta[j] = s;
        }
        double meat[25] = {0};
        for (uint32_t i = 0; i < G; i++) {
            const double *Gi = G_all + (size_t)i * 15;
            const double *hi = h_all + (size_t)i * 5;
            double sc[5];
            for (int j = 0; j < 5; j++) {
                double gb = 0.0;
                for (int k = 0; k < 5; k++) gb += Gi[SYM5_IDX[j][k]] * beta[k];
                sc[j] = hi[j] - gb;
            }
            for (int j = 0; j < 5; j++)
                for (int k = 0; k < 5; k++) meat[j * 5 + k] += sc[j] * sc[k];
        }
        double tmp[25] = {0};
        for (int j = 0; j < 5; j++)
            for (int k = 0; k < 5; k++)
                for (int l = 0; l < 5; l++) tmp[j * 5 + k] += XtX_inv[j * 5 + l] * meat[l * 5 + k];
        for (int j = 0; j < 5; j++)
            for (int k = 0; k < 5; k++) {
                double s = 0.0;
                for (int l = 0; l < 5; l++) s += tmp[j * 5 + l] * XtX_inv[l * 5 + k];
                V[j * 5 + k] = dof_m1 * s;
            }
        for (int j = 0; j < 5; j++) {
            se[j] = sqrt(V[j * 5 + j]);
            ts[j] = beta[j] / se[j];
        }
        for (int m = 0; m < 4; m++) {
            double est = 0.0, var = 0.0;
            for (int j = 0; j < 5; j++) {
                est += CONTRASTS[m][j] * beta[j];
                for (int k = 0; k < 5; k++) var += CONTRASTS[m][j] * V[j * 5 + k] * CONTRASTS[m][k];
            }
            ce[m] = est;
            cse[m] = sqrt(var);
            ct[m] = est / cse[m];
        }
    }

    double eta_log = XY_log_p / XX_p;
    double eta_kwh = XY_kwh_p / XX_p;
    double m2_meat_log = 0.0, m2_meat_kwh = 0.0;
    for (uint32_t i = 0; i < G; i++) {
        double sl = xy_log_p_all[i] - xx_p_all[i] * eta_log;
        double sk = xy_kwh_p_all[i] - xx_p_all[i] * eta_kwh;
        m2_meat_log += sl * sl;
        m2_meat_kwh += sk * sk;
    }
    double se_eta_log = sqrt(dof_m2 * m2_meat_log / (XX_p * XX_p));
    double t_eta_log = eta_log / se_eta_log;
    double se_eta_kwh = sqrt(dof_m2 * m2_meat_kwh / (XX_p * XX_p));
    double t_eta_kwh = eta_kwh / se_eta_kwh;

    double diurnal_eta_log[48], diurnal_se_log[48], diurnal_eta_kwh[48], diurnal_se_kwh[48], diurnal_mean_kwh[48];
    double dof_h = (double)G / (double)(G - 1);
    for (int h = 0; h < 48; h++) {
        double sxx = 0.0, sxl = 0.0, sxk = 0.0;
        for (uint32_t i = 0; i < G; i++) {
            sxx += diurnal_xx[(size_t)i * 48 + h];
            sxl += diurnal_xy_log[(size_t)i * 48 + h];
            sxk += diurnal_xy_kwh[(size_t)i * 48 + h];
        }
        diurnal_mean_kwh[h] = (cnt_hod[h] > 0) ? (sum_kwh_hod[h] / (double)cnt_hod[h]) : 0.0;
        if (sxx > 0.0) {
            double el = sxl / sxx, ek = sxk / sxx;
            double ml = 0.0, mk = 0.0;
            for (uint32_t i = 0; i < G; i++) {
                double xx = diurnal_xx[(size_t)i * 48 + h];
                double sl = diurnal_xy_log[(size_t)i * 48 + h] - xx * el;
                double sk = diurnal_xy_kwh[(size_t)i * 48 + h] - xx * ek;
                ml += sl * sl;
                mk += sk * sk;
            }
            diurnal_eta_log[h] = el;
            diurnal_se_log[h] = sqrt(dof_h * ml / (sxx * sxx));
            diurnal_eta_kwh[h] = ek;
            diurnal_se_kwh[h] = sqrt(dof_h * mk / (sxx * sxx));
        } else {
            diurnal_eta_log[h] = 0.0; diurnal_se_log[h] = 0.0;
            diurnal_eta_kwh[h] = 0.0; diurnal_se_kwh[h] = 0.0;
        }
    }

    /* ---------------- Stage 5: Exact Rademacher Restricted WCB (NEON .2d) ---------------- */
    double t_obs_abs[10];
    for (int m = 0; m < 8; m++) {
        int is_kwh = (m >= 4);
        int ci = m & 3;
        const double *c_vec = CONTRASTS[ci];
        const double *beta = is_kwh ? beta_kwh : beta_log;
        const double *h_all = is_kwh ? h_kwh_all : h_log_all;
        t_obs_abs[m] = fabs(is_kwh ? ct_kwh[ci] : ct_log[ci]);

        double q[5], denom = 0.0, cb = 0.0;
        for (int j = 0; j < 5; j++) {
            double s = 0.0;
            for (int k = 0; k < 5; k++) s += XtX_inv[j * 5 + k] * c_vec[k];
            q[j] = s;
            denom += c_vec[j] * s;
            cb += c_vec[j] * beta[j];
        }
        double beta0[5], scale = cb / denom;
        for (int j = 0; j < 5; j++) beta0[j] = beta[j] - q[j] * scale;

        double *am = a_wcb + (size_t)m * G_s;
        for (uint32_t i = 0; i < G; i++) {
            const double *Gi = G_all + (size_t)i * 15;
            const double *hi = h_all + (size_t)i * 5;
            double av = 0.0;
            for (int j = 0; j < 5; j++) {
                double gb = 0.0, gq = 0.0;
                for (int k = 0; k < 5; k++) {
                    double gjk = Gi[SYM5_IDX[j][k]];
                    gb += gjk * beta0[k];
                    gq += gjk * q[k];
                }
                double s0j = hi[j] - gb;
                s0_soa[((size_t)m * 5 + j) * G_s + i] = s0j;
                u_soa[((size_t)m * 5 + j) * G_s + i] = gq;
                av += s0j * q[j];
            }
            am[i] = av;
        }
    }
    t_obs_abs[8] = fabs(t_eta_log);
    t_obs_abs[9] = fabs(t_eta_kwh);
    double inv_XX_p = 1.0 / XX_p;
    double *a8 = a_wcb + 8ULL * G_s;
    double *a9 = a_wcb + 9ULL * G_s;
    for (uint32_t i = 0; i < G; i++) {
        a8[i] = xy_log_p_all[i] * inv_XX_p;
        a9[i] = xy_kwh_p_all[i] * inv_XX_p;
        u_m2[i] = xx_p_all[i] * inv_XX_p;
    }

    uint32_t exceed[10] = {0};
    uint64_t rng = hdr.seed;
    for (uint32_t b_idx = 0; b_idx < B; b_idx++) {
        for (uint32_t i = 0; i < G; i++) w_buf[i] = (splitmix64_next(&rng) & 1ULL) ? 1.0 : -1.0;
        if (G < G_s) w_buf[G] = 0.0;
        for (int m = 0; m < 8; m++) {
            const double *s0_0 = s0_soa + ((size_t)m * 5 + 0) * G_s;
            const double *s0_1 = s0_soa + ((size_t)m * 5 + 1) * G_s;
            const double *s0_2 = s0_soa + ((size_t)m * 5 + 2) * G_s;
            const double *s0_3 = s0_soa + ((size_t)m * 5 + 3) * G_s;
            const double *s0_4 = s0_soa + ((size_t)m * 5 + 4) * G_s;
            double ds[5];
#if defined(__aarch64__)
            float64x2_t d0 = vdupq_n_f64(0), d1 = vdupq_n_f64(0), d2 = vdupq_n_f64(0), d3 = vdupq_n_f64(0), d4 = vdupq_n_f64(0);
            for (uint32_t i = 0; i < G_s; i += 2) {
                float64x2_t vw = vld1q_f64(w_buf + i);
                d0 = vfmaq_f64(d0, vw, vld1q_f64(s0_0 + i));
                d1 = vfmaq_f64(d1, vw, vld1q_f64(s0_1 + i));
                d2 = vfmaq_f64(d2, vw, vld1q_f64(s0_2 + i));
                d3 = vfmaq_f64(d3, vw, vld1q_f64(s0_3 + i));
                d4 = vfmaq_f64(d4, vw, vld1q_f64(s0_4 + i));
            }
            ds[0] = vaddvq_f64(d0); ds[1] = vaddvq_f64(d1); ds[2] = vaddvq_f64(d2);
            ds[3] = vaddvq_f64(d3); ds[4] = vaddvq_f64(d4);
#else
            ds[0] = ds[1] = ds[2] = ds[3] = ds[4] = 0.0;
            for (uint32_t i = 0; i < G; i++) {
                double wi = w_buf[i];
                ds[0] += wi * s0_0[i]; ds[1] += wi * s0_1[i]; ds[2] += wi * s0_2[i];
                ds[3] += wi * s0_3[i]; ds[4] += wi * s0_4[i];
            }
#endif
            double db[5];
            for (int j = 0; j < 5; j++) {
                db[j] = XtX_inv[j * 5 + 0] * ds[0] + XtX_inv[j * 5 + 1] * ds[1] +
                        XtX_inv[j * 5 + 2] * ds[2] + XtX_inv[j * 5 + 3] * ds[3] +
                        XtX_inv[j * 5 + 4] * ds[4];
            }
            const double *c_vec = CONTRASTS[m & 3];
            double num = c_vec[0] * db[0] + c_vec[1] * db[1] + c_vec[2] * db[2] +
                         c_vec[3] * db[3] + c_vec[4] * db[4];

            const double *am = a_wcb + (size_t)m * G_s;
            const double *u0 = u_soa + ((size_t)m * 5 + 0) * G_s;
            const double *u1 = u_soa + ((size_t)m * 5 + 1) * G_s;
            const double *u2 = u_soa + ((size_t)m * 5 + 2) * G_s;
            const double *u3 = u_soa + ((size_t)m * 5 + 3) * G_s;
            const double *u4 = u_soa + ((size_t)m * 5 + 4) * G_s;
            double sum_sq;
#if defined(__aarch64__)
            float64x2_t vdb0 = vdupq_n_f64(db[0]), vdb1 = vdupq_n_f64(db[1]), vdb2 = vdupq_n_f64(db[2]);
            float64x2_t vdb3 = vdupq_n_f64(db[3]), vdb4 = vdupq_n_f64(db[4]);
            float64x2_t vsq = vdupq_n_f64(0.0);
            for (uint32_t i = 0; i < G_s; i += 2) {
                float64x2_t qsi = vmulq_f64(vld1q_f64(w_buf + i), vld1q_f64(am + i));
                qsi = vfmsq_f64(qsi, vld1q_f64(u0 + i), vdb0);
                qsi = vfmsq_f64(qsi, vld1q_f64(u1 + i), vdb1);
                qsi = vfmsq_f64(qsi, vld1q_f64(u2 + i), vdb2);
                qsi = vfmsq_f64(qsi, vld1q_f64(u3 + i), vdb3);
                qsi = vfmsq_f64(qsi, vld1q_f64(u4 + i), vdb4);
                vsq = vfmaq_f64(vsq, qsi, qsi);
            }
            sum_sq = vaddvq_f64(vsq);
#else
            sum_sq = 0.0;
            for (uint32_t i = 0; i < G; i++) {
                double qsi = w_buf[i] * am[i] -
                             (u0[i] * db[0] + u1[i] * db[1] + u2[i] * db[2] + u3[i] * db[3] + u4[i] * db[4]);
                sum_sq += qsi * qsi;
            }
#endif
            double v_star = dof_m1 * sum_sq;
            if (v_star > 0.0 && (fabs(num) / sqrt(v_star)) >= t_obs_abs[m]) exceed[m]++;
        }

        double d8, d9, sq8, sq9;
#if defined(__aarch64__)
        float64x2_t vd8 = vdupq_n_f64(0.0), vd9 = vdupq_n_f64(0.0);
        for (uint32_t i = 0; i < G_s; i += 2) {
            float64x2_t vw = vld1q_f64(w_buf + i);
            vd8 = vfmaq_f64(vd8, vw, vld1q_f64(a8 + i));
            vd9 = vfmaq_f64(vd9, vw, vld1q_f64(a9 + i));
        }
        d8 = vaddvq_f64(vd8);
        d9 = vaddvq_f64(vd9);
        float64x2_t v8b = vdupq_n_f64(d8), v9b = vdupq_n_f64(d9);
        float64x2_t vsq8 = vdupq_n_f64(0.0), vsq9 = vdupq_n_f64(0.0);
        for (uint32_t i = 0; i < G_s; i += 2) {
            float64x2_t vw = vld1q_f64(w_buf + i);
            float64x2_t vu = vld1q_f64(u_m2 + i);
            float64x2_t q8 = vfmsq_f64(vmulq_f64(vw, vld1q_f64(a8 + i)), vu, v8b);
            float64x2_t q9 = vfmsq_f64(vmulq_f64(vw, vld1q_f64(a9 + i)), vu, v9b);
            vsq8 = vfmaq_f64(vsq8, q8, q8);
            vsq9 = vfmaq_f64(vsq9, q9, q9);
        }
        sq8 = vaddvq_f64(vsq8);
        sq9 = vaddvq_f64(vsq9);
#else
        d8 = d9 = sq8 = sq9 = 0.0;
        for (uint32_t i = 0; i < G; i++) { d8 += w_buf[i] * a8[i]; d9 += w_buf[i] * a9[i]; }
        for (uint32_t i = 0; i < G; i++) {
            double q8 = w_buf[i] * a8[i] - d8 * u_m2[i];
            double q9 = w_buf[i] * a9[i] - d9 * u_m2[i];
            sq8 += q8 * q8; sq9 += q9 * q9;
        }
#endif
        double v8 = dof_m2 * sq8, v9 = dof_m2 * sq9;
        if (v8 > 0.0 && (fabs(d8) / sqrt(v8)) >= t_obs_abs[8]) exceed[8]++;
        if (v9 > 0.0 && (fabs(d9) / sqrt(v9)) >= t_obs_abs[9]) exceed[9]++;
    }

    double wcb_p_log[4], wcb_p_kwh[4];
    for (int m = 0; m < 4; m++) {
        wcb_p_log[m] = (double)exceed[m] / (double)B;
        wcb_p_kwh[m] = (double)exceed[m + 4] / (double)B;
    }
    double wcb_p_eta_log = (double)exceed[8] / (double)B;
    double wcb_p_eta_kwh = (double)exceed[9] / (double)B;

    uint64_t elapsed_ticks = read_ticks() - t_start_ticks;
    uint64_t elapsed_ns = ticks_to_ns(elapsed_ticks, freq_hz);

    uint8_t out_buf[3008];
    SmtoHeader oh = {SMTO_MAGIC, 1, G, T, R, B, N, elapsed_ticks, freq_hz, elapsed_ns, max_map, 0};
    memcpy(out_buf, &oh, sizeof(oh));
    double *dp = (double *)(out_buf + 64);
    int oi = 0;
    dp[oi++] = total_kwh / (double)N;
    dp[oi++] = total_y_log / (double)N;
    dp[oi++] = (double)zero_cnt / (double)N;
    dp[oi++] = (double)g_tou / (double)G;
    dp[oi++] = map_final_max_da;
    dp[oi++] = dof_m1;
    dp[oi++] = dof_m2;
    dp[oi++] = 0.0;

    for (int j = 0; j < 5; j++) dp[oi++] = beta_log[j];
    for (int j = 0; j < 5; j++) dp[oi++] = se_log[j];
    for (int j = 0; j < 5; j++) dp[oi++] = t_log[j];
    for (int j = 0; j < 25; j++) dp[oi++] = V_log[j];
    for (int j = 0; j < 4; j++) dp[oi++] = c_log[j];
    for (int j = 0; j < 4; j++) dp[oi++] = cse_log[j];
    for (int j = 0; j < 4; j++) dp[oi++] = ct_log[j];
    for (int j = 0; j < 4; j++) dp[oi++] = wcb_p_log[j];

    for (int j = 0; j < 5; j++) dp[oi++] = beta_kwh[j];
    for (int j = 0; j < 5; j++) dp[oi++] = se_kwh[j];
    for (int j = 0; j < 5; j++) dp[oi++] = t_kwh[j];
    for (int j = 0; j < 25; j++) dp[oi++] = V_kwh[j];
    for (int j = 0; j < 4; j++) dp[oi++] = c_kwh[j];
    for (int j = 0; j < 4; j++) dp[oi++] = cse_kwh[j];
    for (int j = 0; j < 4; j++) dp[oi++] = ct_kwh[j];
    for (int j = 0; j < 4; j++) dp[oi++] = wcb_p_kwh[j];

    dp[oi++] = eta_log; dp[oi++] = se_eta_log; dp[oi++] = t_eta_log; dp[oi++] = wcb_p_eta_log;
    dp[oi++] = eta_kwh; dp[oi++] = se_eta_kwh; dp[oi++] = t_eta_kwh; dp[oi++] = wcb_p_eta_kwh;

    for (int h = 0; h < 48; h++) dp[oi++] = diurnal_eta_log[h];
    for (int h = 0; h < 48; h++) dp[oi++] = diurnal_se_log[h];
    for (int h = 0; h < 48; h++) dp[oi++] = diurnal_eta_kwh[h];
    for (int h = 0; h < 48; h++) dp[oi++] = diurnal_se_kwh[h];
    for (int h = 0; h < 48; h++) dp[oi++] = diurnal_mean_kwh[h];

    for (int j = 0; j < oi; j++) {
        if (!is_finite_f64(dp[j])) return 7;
    }

    int out_fd = open(argv[2], O_WRONLY | O_CREAT, 0644);
    if (out_fd < 0) {
        (void)close(in_fd);
        return 4;
    }
    struct stat st_out;
    if (fstat(out_fd, &st_out) != 0 || (st_out.st_dev == st_in.st_dev && st_out.st_ino == st_in.st_ino)) {
        (void)close(out_fd);
        (void)close(in_fd);
        return 4;
    }
    if (ftruncate(out_fd, 0) != 0) {
        (void)close(out_fd);
        (void)close(in_fd);
        return 5;
    }
    size_t sent = 0;
    while (sent < sizeof(out_buf)) {
        ssize_t nw = write(out_fd, out_buf + sent, sizeof(out_buf) - sent);
        if (nw <= 0) {
            (void)close(out_fd);
            (void)close(in_fd);
            return 5;
        }
        sent += (size_t)nw;
    }
    if (close(out_fd) != 0) {
        (void)close(in_fd);
        return 5;
    }
    if (close(in_fd) != 0) {
        return 2;
    }

    printf("elapsed_ticks=%llu cntfrq_hz=%llu elapsed_ns=%llu eta_kwh=%.9f eta_log=%.9f\n",
           (unsigned long long)elapsed_ticks, (unsigned long long)freq_hz,
           (unsigned long long)elapsed_ns, eta_kwh, eta_log);
    return 0;
}
