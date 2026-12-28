package com.panamamatrix.simd;

import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.VectorMask;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * High-precision, branchless 256-bit SIMD mathematical primitives implemented
 * entirely with {@link FloatVector#SPECIES_256} (8 float32 lanes per AVX2 register).
 *
 * All polynomials operate directly inside hardware vector registers using FMA
 * (Fused Multiply-Add) with zero scalar fallbacks and zero heap allocations.
 */
public final class FastMathSimd {

    public static final VectorSpecies<Float> F256 = FloatVector.SPECIES_256;
    public static final VectorSpecies<Integer> I256 = IntVector.SPECIES_256;

    // Constant vectors cached in static final fields for JIT constant folding
    private static final FloatVector ZERO = FloatVector.zero(F256);
    private static final FloatVector HALF = FloatVector.broadcast(F256, 0.5f);
    private static final FloatVector ONE = FloatVector.broadcast(F256, 1.0f);
    private static final FloatVector TWO = FloatVector.broadcast(F256, 2.0f);
    private static final FloatVector INV_SQRT_2PI = FloatVector.broadcast(F256, 0.3989422804014327f);

    // exp(x) Cody-Waite range reduction constants
    private static final FloatVector EXP_MIN = FloatVector.broadcast(F256, -87.3f);
    private static final FloatVector EXP_MAX = FloatVector.broadcast(F256, 88.3762626647949f);
    private static final FloatVector LOG2E = FloatVector.broadcast(F256, 1.4426950408889634f);
    private static final FloatVector MAGIC_ROUND = FloatVector.broadcast(F256, 12582912.0f); // 1.5 * 2^23
    private static final IntVector MAGIC_ROUND_BITS = IntVector.broadcast(I256, 0x4B400000);
    private static final IntVector EXP_BIAS = IntVector.broadcast(I256, 127);
    private static final FloatVector LN2_HI = FloatVector.broadcast(F256, 0.693145751953125f);
    private static final FloatVector LN2_LO = FloatVector.broadcast(F256, 1.428606765330187e-6f);
    private static final FloatVector EXP_C1 = FloatVector.broadcast(F256, 1.0f);
    private static final FloatVector EXP_C2 = FloatVector.broadcast(F256, 0.5f);
    private static final FloatVector EXP_C3 = FloatVector.broadcast(F256, 0.1666666716337204f);
    private static final FloatVector EXP_C4 = FloatVector.broadcast(F256, 0.0416666679084301f);
    private static final FloatVector EXP_C5 = FloatVector.broadcast(F256, 0.008333333767950535f);
    private static final FloatVector EXP_C6 = FloatVector.broadcast(F256, 0.0013888889225199819f);

    // log(x) constants
    private static final FloatVector LN2 = FloatVector.broadcast(F256, 0.6931471805599453f);
    private static final IntVector SQRT2_BITS = IntVector.broadcast(I256, 0x3FB504F3); // floatToRawIntBits(sqrt(2))
    private static final IntVector MANTISSA_MASK = IntVector.broadcast(I256, 0x007FFFFF);
    private static final IntVector ONE_BITS = IntVector.broadcast(I256, 0x3F800000);
    private static final FloatVector LOG_P1 = FloatVector.broadcast(F256, 2.0f);
    private static final FloatVector LOG_P3 = FloatVector.broadcast(F256, 0.6666666865348816f);
    private static final FloatVector LOG_P5 = FloatVector.broadcast(F256, 0.4000000059604645f);
    private static final FloatVector LOG_P7 = FloatVector.broadcast(F256, 0.2857142984867096f);
    private static final FloatVector LOG_P9 = FloatVector.broadcast(F256, 0.2222222238779068f);

    // Abramowitz & Stegun 7.1.26 normal CDF constants
    private static final FloatVector CDF_P = FloatVector.broadcast(F256, 0.2316419f);
    private static final FloatVector CDF_B1 = FloatVector.broadcast(F256, 0.319381530f);
    private static final FloatVector CDF_B2 = FloatVector.broadcast(F256, -0.356563782f);
    private static final FloatVector CDF_B3 = FloatVector.broadcast(F256, 1.781477937f);
    private static final FloatVector CDF_B4 = FloatVector.broadcast(F256, -1.821255978f);
    private static final FloatVector CDF_B5 = FloatVector.broadcast(F256, 1.330274429f);

    // cos(2*pi*u) constants for Box-Muller (domain folded to [0, pi/2])
    private static final FloatVector TWO_PI = FloatVector.broadcast(F256, 6.283185307179586f);
    private static final FloatVector PI = FloatVector.broadcast(F256, 3.141592653589793f);
    private static final FloatVector HALF_PI = FloatVector.broadcast(F256, 1.5707963267948966f);
    private static final FloatVector COS_C2 = FloatVector.broadcast(F256, -0.5f);
    private static final FloatVector COS_C4 = FloatVector.broadcast(F256, 0.0416666679084301f);
    private static final FloatVector COS_C6 = FloatVector.broadcast(F256, -0.0013888889225199819f);
    private static final FloatVector COS_C8 = FloatVector.broadcast(F256, 2.4801587642286904e-5f);
    private static final FloatVector COS_C10 = FloatVector.broadcast(F256, -2.755731922398589e-7f);

    private FastMathSimd() {}

    /**
     * Vectorized float32 exp(x) using Cody-Waite reduction and degree-6 Taylor polynomial.
     * Max relative error &lt; 3e-7 over [-87.3, 88.37].
     */
    public static FloatVector exp(FloatVector x) {
        FloatVector clamped = x.max(EXP_MIN).min(EXP_MAX);
        FloatVector y = clamped.mul(LOG2E);
        FloatVector yBias = y.add(MAGIC_ROUND);
        FloatVector kf = yBias.sub(MAGIC_ROUND);
        IntVector ki = yBias.reinterpretAsInts().sub(MAGIC_ROUND_BITS);

        // r = clamped - k * ln(2) in split precision
        FloatVector r = kf.neg().fma(LN2_HI, clamped);
        r = kf.neg().fma(LN2_LO, r);

        // Horner polynomial: 1 + r*(1 + r*(1/2 + r*(1/6 + r*(1/24 + r*(1/120 + r/720)))))
        FloatVector poly = r.fma(EXP_C6, EXP_C5);
        poly = poly.fma(r, EXP_C4);
        poly = poly.fma(r, EXP_C3);
        poly = poly.fma(r, EXP_C2);
        poly = poly.fma(r, EXP_C1);
        poly = poly.fma(r, ONE);

        // Reconstruct 2^k via IEEE-754 exponent bits
        FloatVector scale = ki.add(EXP_BIAS).lanewise(VectorOperators.LSHL, 23).reinterpretAsFloats();
        return poly.mul(scale);
    }

    /**
     * Vectorized float32 natural log(x) for positive normal floats.
     * Uses pure branchless integer bit-manipulation for [sqrt(0.5), sqrt(2)]
     * normalization (zero VectorMask casts, zero heap boxing).
     * Max relative error &lt; 1e-6 across positive IEEE-754 range.
     */
    public static FloatVector log(FloatVector x) {
        IntVector bits = x.reinterpretAsInts();
        IntVector e = bits.lanewise(VectorOperators.LSHR, 23).sub(EXP_BIAS);
        IntVector mBits = bits.and(MANTISSA_MASK).or(ONE_BITS);

        // Positive normal float bits preserve ordering: inc = 1 if m > sqrt(2), else 0
        IntVector inc = SQRT2_BITS.sub(mBits).lanewise(VectorOperators.LSHR, 31);
        mBits = mBits.sub(inc.lanewise(VectorOperators.LSHL, 23));
        e = e.add(inc);
        FloatVector m = mBits.reinterpretAsFloats();

        // z = (m - 1) / (m + 1), ln(m) = z * (2 + u*(2/3 + u*(2/5 + u*(2/7 + u*2/9))))
        FloatVector z = m.sub(ONE).div(m.add(ONE));
        FloatVector u = z.mul(z);
        FloatVector poly = u.fma(LOG_P9, LOG_P7);
        poly = poly.fma(u, LOG_P5);
        poly = poly.fma(u, LOG_P3);
        poly = poly.fma(u, LOG_P1);

        FloatVector ef = (FloatVector) e.convertShape(VectorOperators.I2F, F256, 0);
        return ef.fma(LN2, z.mul(poly));
    }

    /** Standard normal PDF: phi(x) = (1 / sqrt(2*pi)) * exp(-0.5 * x^2). */
    public static FloatVector normPdf(FloatVector x) {
        return exp(x.mul(x).mul(-0.5f)).mul(INV_SQRT_2PI);
    }

    /**
     * Standard normal CDF given precomputed phi(x) = normPdf(x).
     * Reusing phi(x) eliminates an entire redundant exp() evaluation in Black-Scholes!
     */
    public static FloatVector normCdfFromPdf(FloatVector x, FloatVector phi) {
        FloatVector a = x.abs();
        FloatVector t = ONE.div(a.fma(CDF_P, ONE));

        FloatVector poly = t.fma(CDF_B5, CDF_B4);
        poly = poly.fma(t, CDF_B3);
        poly = poly.fma(t, CDF_B2);
        poly = poly.fma(t, CDF_B1);
        poly = poly.mul(t);

        FloatVector tail = phi.mul(poly);
        VectorMask<Float> nonNeg = x.compare(VectorOperators.GE, ZERO);
        return tail.blend(ONE.sub(tail), nonNeg);
    }

    /** Standard normal CDF: Phi(x). Max error &lt; 1e-7. */
    public static FloatVector normCdf(FloatVector x) {
        return normCdfFromPdf(x, normPdf(x));
    }

    /**
     * Vectorized cos(2 * pi * u) for u in [0, 1], used by AVX2 Box-Muller Monte Carlo.
     */
    public static FloatVector cosTwoPi(FloatVector u) {
        // Fold angle theta = 2*pi*u into [0, pi]
        FloatVector theta = u.mul(TWO_PI);
        VectorMask<Float> gtPi = theta.compare(VectorOperators.GT, PI);
        theta = theta.blend(TWO_PI.sub(theta), gtPi);

        // Fold [0, pi] into [0, pi/2], remembering sign flip
        VectorMask<Float> negate = theta.compare(VectorOperators.GT, HALF_PI);
        FloatVector a = theta.blend(PI.sub(theta), negate);

        FloatVector x2 = a.mul(a);
        FloatVector poly = x2.fma(COS_C10, COS_C8);
        poly = poly.fma(x2, COS_C6);
        poly = poly.fma(x2, COS_C4);
        poly = poly.fma(x2, COS_C2);
        poly = poly.fma(x2, ONE);
        return poly.blend(poly.neg(), negate);
    }
}
