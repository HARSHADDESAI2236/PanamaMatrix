/**
 * PanamaMatrix Native Math Library (panama_math.c)
 *
 * Pure C high-performance numerical kernels invoked directly from Java 25
 * via Project Panama's Linker and SymbolLookup APIs — ZERO JNI wrapper code.
 *
 * Compile (Windows MSVC x64):
 *   cl /O2 /arch:AVX2 /fp:fast /LD /Fe:panama_math.dll panama_math.c
 * Compile (Linux/macOS GCC/Clang):
 *   cc -O3 -mavx2 -mfma -ffast-math -shared -fPIC -o libpanama_math.so panama_math.c -lm
 */

#include <stdint.h>
#include <math.h>

#if defined(_WIN32) || defined(_WIN64)
  #define PM_EXPORT __declspec(dllexport)
#else
  #define PM_EXPORT __attribute__((visibility("default")))
#endif

static const float INV_SQRT_2PI = 0.3989422804014327f;

/* Fast high-precision Abramowitz & Stegun 7.1.26 standard normal CDF given phi(|x|) */
static inline float norm_cdf_from_pdf(float x, float phi) {
    float a = fabsf(x);
    float t = 1.0f / (1.0f + 0.2316419f * a);
    float poly = t * (0.319381530f
               + t * (-0.356563782f
               + t * (1.781477937f
               + t * (-1.821255978f
               + t * 1.330274429f))));
    float tail = phi * poly;
    return (x >= 0.0f) ? (1.0f - tail) : tail;
}

static inline float norm_cdf_f(float x) {
    float phi = INV_SQRT_2PI * expf(-0.5f * x * x);
    return norm_cdf_from_pdf(x, phi);
}

/* SplitMix64 + xoshiro128+ fast deterministic PRNG for native Monte Carlo */
static inline uint64_t splitmix64(uint64_t* state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline uint32_t rotl32(uint32_t x, int k) {
    return (x << k) | (x >> (32 - k));
}

static inline float next_uniform_open(uint32_t s[4]) {
    uint32_t result = s[0] + s[3];
    uint32_t t = s[1] << 9;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl32(s[3], 11);
    /* Map strictly into (0, 1) using 24-bit mantissa */
    return ((float)(result >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

/**
 * Returns library ABI version (20260401 = 100).
 */
PM_EXPORT int32_t pm_version(void) {
    return 100;
}

/**
 * Parallelizable element-wise multiplication: out[i] = a[i] * b[i]
 */
PM_EXPORT void pm_elementwise_mul(
    const float* a,
    const float* b,
    float* out,
    int64_t n
) {
    for (int64_t i = 0; i < n; i++) {
        out[i] = a[i] * b[i];
    }
}

/**
 * Double-accumulated float dot product (BLAS sdot equivalent).
 */
PM_EXPORT double pm_dot(
    const float* a,
    const float* b,
    int64_t n
) {
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++) {
        sum += (double)a[i] * (double)b[i];
    }
    return sum;
}

/**
 * Cache-friendly row-major SGEMM (BLAS equivalent):
 *   C = alpha * A(m x k) * B(k x n) + beta * C(m x n)
 */
PM_EXPORT void pm_sgemm(
    int32_t m,
    int32_t n,
    int32_t k,
    float alpha,
    const float* a,
    const float* b,
    float beta,
    float* c
) {
    for (int32_t i = 0; i < m; i++) {
        float* c_row = c + (int64_t)i * n;
        if (beta == 0.0f) {
            for (int32_t j = 0; j < n; j++) {
                c_row[j] = 0.0f;
            }
        } else if (beta != 1.0f) {
            for (int32_t j = 0; j < n; j++) {
                c_row[j] *= beta;
            }
        }
        const float* a_row = a + (int64_t)i * k;
        for (int32_t p = 0; p < k; p++) {
            float aip = alpha * a_row[p];
            const float* b_row = b + (int64_t)p * n;
            for (int32_t j = 0; j < n; j++) {
                c_row[j] += aip * b_row[j];
            }
        }
    }
}

/**
 * Vectorizable Black-Scholes European Option Pricing + Greeks batch kernel.
 * Directly operates on off-heap Panama MemorySegment pointers (SoA layout).
 */
PM_EXPORT void pm_black_scholes_greeks_batch(
    int64_t n,
    const float* spot,
    const float* strike,
    const float* rate,
    const float* vol,
    const float* time_to_expiry,
    const int32_t* is_call,
    float* out_price,
    float* out_delta,
    float* out_gamma,
    float* out_vega,
    float* out_theta
) {
    for (int64_t i = 0; i < n; i++) {
        float s = spot[i];
        float k = strike[i];
        float r = rate[i];
        float v = vol[i];
        float t = time_to_expiry[i];
        int32_t call = is_call[i];

        if (t <= 1e-7f || v <= 1e-7f || s <= 0.0f || k <= 0.0f) {
            float df = expf(-r * (t > 0.0f ? t : 0.0f));
            float intrinsic = call ? (s - k) : (k - s);
            if (intrinsic < 0.0f) intrinsic = 0.0f;
            float delta = call ? (s > k ? 1.0f : 0.0f) : (s < k ? -1.0f : 0.0f);
            (void)df;
            out_price[i] = intrinsic;
            out_delta[i] = delta;
            out_gamma[i] = 0.0f;
            out_vega[i] = 0.0f;
            out_theta[i] = 0.0f;
            continue;
        }

        float sqrt_t = sqrtf(t);
        float vol_sqrt_t = v * sqrt_t;
        float inv_vol_sqrt_t = 1.0f / vol_sqrt_t;
        float d1 = (logf(s / k) + (r + 0.5f * v * v) * t) * inv_vol_sqrt_t;
        float d2 = d1 - vol_sqrt_t;

        float phi1 = INV_SQRT_2PI * expf(-0.5f * d1 * d1);
        float phi2 = INV_SQRT_2PI * expf(-0.5f * d2 * d2);
        float nd1 = norm_cdf_from_pdf(d1, phi1);
        float nd2 = norm_cdf_from_pdf(d2, phi2);
        float disc_k = k * expf(-r * t);

        float call_price = s * nd1 - disc_k * nd2;
        float put_price = call_price - s + disc_k;
        float price = call ? call_price : put_price;
        float delta = call ? nd1 : (nd1 - 1.0f);
        float gamma = phi1 / (s * vol_sqrt_t);
        float vega = s * phi1 * sqrt_t;
        float theta_lead = -(s * phi1 * v) / (2.0f * sqrt_t);
        float theta = call
            ? (theta_lead - r * disc_k * nd2)
            : (theta_lead + r * disc_k * (1.0f - nd2));

        out_price[i] = price;
        out_delta[i] = delta;
        out_gamma[i] = gamma;
        out_vega[i] = vega;
        out_theta[i] = theta;
    }
}

/**
 * Antithetic-variate Monte Carlo European Option pricing kernel operating directly
 * on off-heap MemorySegment arrays. Uses Box-Muller transforms in pairs.
 */
PM_EXPORT void pm_monte_carlo_batch(
    int64_t n_options,
    int32_t n_paths,
    uint64_t seed,
    const float* spot,
    const float* strike,
    const float* rate,
    const float* vol,
    const float* time_to_expiry,
    const int32_t* is_call,
    float* out_price
) {
    const float TWO_PI = 6.283185307179586f;
    int32_t pairs = (n_paths + 1) / 2;
    float inv_paths = 1.0f / (float)(pairs * 2);

    for (int64_t i = 0; i < n_options; i++) {
        uint64_t sm = seed + (uint64_t)i * 0x9e3779b97f4a7c15ULL;
        uint64_t a = splitmix64(&sm);
        uint64_t b = splitmix64(&sm);
        uint32_t st[4] = {
            (uint32_t)a, (uint32_t)(a >> 32),
            (uint32_t)b, (uint32_t)(b >> 32)
        };

        float s = spot[i];
        float k = strike[i];
        float r = rate[i];
        float v = vol[i];
        float t = time_to_expiry[i];
        int32_t call = is_call[i];

        float drift = (r - 0.5f * v * v) * t;
        float diff = v * sqrtf(t);
        float disc = expf(-r * t);
        float sum_payoff = 0.0f;

        for (int32_t p = 0; p < pairs; p++) {
            float u1 = next_uniform_open(st);
            float u2 = next_uniform_open(st);
            float radius = sqrtf(-2.0f * logf(u1));
            float z = radius * cosf(TWO_PI * u2);

            float st_pos = s * expf(drift + diff * z);
            float st_neg = s * expf(drift - diff * z);
            float pay_pos = call ? (st_pos - k) : (k - st_pos);
            float pay_neg = call ? (st_neg - k) : (k - st_neg);
            if (pay_pos > 0.0f) sum_payoff += pay_pos;
            if (pay_neg > 0.0f) sum_payoff += pay_neg;
        }
        out_price[i] = disc * sum_payoff * inv_paths;
    }
}
