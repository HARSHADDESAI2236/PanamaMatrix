package com.panamamatrix.simd;

/**
 * Week 1 Baseline: Standard scalar Java implementation operating on on-heap
 * {@code float[]} arrays using {@link Math#log}, {@link Math#exp}, and {@link Math#sqrt}.
 *
 * Establishes an honest performance &amp; accuracy baseline for the Mid-Project Review
 * SIMD Audit (comparing against {@link VectorSimdEngine} and {@code NativeMathLinker}).
 */
public final class ScalarBaselineEngine {

    private static final float INV_SQRT_2PI = 0.3989422804014327f;

    private ScalarBaselineEngine() {}

    /** Abramowitz &amp; Stegun 7.1.26 normal CDF using standard scalar Math.exp. */
    public static double normCdf(double x) {
        double a = Math.abs(x);
        double phi = 0.39894228040143267794 * Math.exp(-0.5 * a * a);
        double t = 1.0 / (1.0 + 0.2316419 * a);
        double poly = t * (0.319381530
                + t * (-0.356563782
                + t * (1.781477937
                + t * (-1.821255978
                + t * 1.330274429))));
        double tail = phi * poly;
        return x >= 0.0 ? (1.0 - tail) : tail;
    }

    /** Element-wise multiplication baseline on Java heap arrays. */
    public static void elementwiseMul(float[] a, float[] b, float[] out, int n) {
        for (int i = 0; i < n; i++) {
            out[i] = a[i] * b[i];
        }
    }

    /** Scalar row-major SGEMM baseline: C = alpha * A(m x k) * B(k x n) + beta * C(m x n). */
    public static void sgemm(int m, int n, int k, float alpha, float[] a, float[] b, float beta, float[] c) {
        for (int i = 0; i < m; i++) {
            int cRow = i * n;
            if (beta == 0.0f) {
                for (int j = 0; j < n; j++) {
                    c[cRow + j] = 0.0f;
                }
            } else if (beta != 1.0f) {
                for (int j = 0; j < n; j++) {
                    c[cRow + j] *= beta;
                }
            }
            int aRow = i * k;
            for (int p = 0; p < k; p++) {
                float aip = alpha * a[aRow + p];
                int bRow = p * n;
                for (int j = 0; j < n; j++) {
                    c[cRow + j] += aip * b[bRow + j];
                }
            }
        }
    }

    /**
     * Computes Black-Scholes option prices and all primary Greeks (Delta, Gamma,
     * Vega, Theta) for an entire portfolio on standard Java heap arrays.
     */
    public static void priceAndGreeks(
            int n,
            float[] spot,
            float[] strike,
            float[] rate,
            float[] vol,
            float[] timeToExpiry,
            int[] isCall,
            float[] outPrice,
            float[] outDelta,
            float[] outGamma,
            float[] outVega,
            float[] outTheta
    ) {
        for (int i = 0; i < n; i++) {
            double s = spot[i];
            double k = strike[i];
            double r = rate[i];
            double v = vol[i];
            double t = timeToExpiry[i];
            boolean call = isCall[i] != 0;

            if (t <= 1e-7 || v <= 1e-7 || s <= 0.0 || k <= 0.0) {
                double intrinsic = call ? Math.max(s - k, 0.0) : Math.max(k - s, 0.0);
                double delta = call ? (s > k ? 1.0 : 0.0) : (s < k ? -1.0 : 0.0);
                outPrice[i] = (float) intrinsic;
                outDelta[i] = (float) delta;
                outGamma[i] = 0.0f;
                outVega[i] = 0.0f;
                outTheta[i] = 0.0f;
                continue;
            }

            double sqrtT = Math.sqrt(t);
            double volSqrtT = v * sqrtT;
            double d1 = (Math.log(s / k) + (r + 0.5 * v * v) * t) / volSqrtT;
            double d2 = d1 - volSqrtT;

            double phi1 = INV_SQRT_2PI * Math.exp(-0.5 * d1 * d1);
            double nd1 = normCdf(d1);
            double nd2 = normCdf(d2);
            double discK = k * Math.exp(-r * t);

            double callPrice = s * nd1 - discK * nd2;
            double putPrice = callPrice - s + discK;
            double thetaLead = -(s * phi1 * v) / (2.0 * sqrtT);

            outPrice[i] = (float) (call ? callPrice : putPrice);
            outDelta[i] = (float) (call ? nd1 : (nd1 - 1.0));
            outGamma[i] = (float) (phi1 / (s * volSqrtT));
            outVega[i] = (float) (s * phi1 * sqrtT);
            outTheta[i] = (float) (call
                    ? (thetaLead - r * discK * nd2)
                    : (thetaLead + r * discK * (1.0 - nd2)));
        }
    }

    /**
     * Standard scalar Java Monte Carlo European option pricing baseline using
     * antithetic variates and Box-Muller transforms (xoshiro128+ PRNG).
     */
    public static void priceMonteCarlo(
            int nOptions,
            int nPaths,
            long seed,
            float[] spot,
            float[] strike,
            float[] rate,
            float[] vol,
            float[] timeToExpiry,
            int[] isCall,
            float[] outPrice
    ) {
        int pairs = (nPaths + 1) / 2;
        double invPaths = 1.0 / (pairs * 2.0);
        double twoPi = 2.0 * Math.PI;

        for (int i = 0; i < nOptions; i++) {
            long sm = seed + (long) i * 0x9e3779b97f4a7c15L;
            long a = splitMix64(sm);
            long b = splitMix64(sm + 0x9e3779b97f4a7c15L);
            int s0 = (int) a;
            int s1 = (int) (a >>> 32);
            int s2 = (int) b;
            int s3 = (int) (b >>> 32);

            double s = spot[i];
            double k = strike[i];
            double r = rate[i];
            double v = vol[i];
            double t = timeToExpiry[i];
            boolean call = isCall[i] != 0;

            double drift = (r - 0.5 * v * v) * t;
            double diff = v * Math.sqrt(t);
            double disc = Math.exp(-r * t);
            double sumPayoff = 0.0;

            for (int p = 0; p < pairs; p++) {
                int r1 = s0 + s3;
                int t1 = s1 << 9;
                s2 ^= s0;
                s3 ^= s1;
                s1 ^= s2;
                s0 ^= s3;
                s2 ^= t1;
                s3 = Integer.rotateLeft(s3, 11);
                double u1 = ((r1 >>> 8) + 0.5) * (1.0 / 16777216.0);

                int r2 = s0 + s3;
                int t2 = s1 << 9;
                s2 ^= s0;
                s3 ^= s1;
                s1 ^= s2;
                s0 ^= s3;
                s2 ^= t2;
                s3 = Integer.rotateLeft(s3, 11);
                double u2 = ((r2 >>> 8) + 0.5) * (1.0 / 16777216.0);

                double z = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(twoPi * u2);
                double stPos = s * Math.exp(drift + diff * z);
                double stNeg = s * Math.exp(drift - diff * z);

                double payPos = call ? (stPos - k) : (k - stPos);
                double payNeg = call ? (stNeg - k) : (k - stNeg);
                if (payPos > 0.0) sumPayoff += payPos;
                if (payNeg > 0.0) sumPayoff += payNeg;
            }
            outPrice[i] = (float) (disc * sumPayoff * invPaths);
        }
    }

    private static long splitMix64(long z) {
        z += 0x9e3779b97f4a7c15L;
        z = (z ^ (z >>> 30)) * 0xbf58476d1ce4e5b9L;
        z = (z ^ (z >>> 27)) * 0x94d049bb133111ebL;
        return z ^ (z >>> 31);
    }
}
