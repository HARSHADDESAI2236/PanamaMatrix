package com.panamamatrix.simd;

import com.panamamatrix.memory.OptionPortfolioSoA;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.VectorMask;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;

/**
 * Week 2 &amp; Week 3 — Module 2: Hardware SIMD Math Engine using
 * {@link FloatVector#SPECIES_256} (256-bit AVX2 registers = 8 float32 ops per cycle)
 * operating DIRECTLY on off-heap Project Panama {@link MemorySegment} buffers.
 *
 * Zero heap allocation, zero GC pauses, zero intermediate array copies.
 */
public final class VectorSimdEngine {

    public static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_256;
    public static final VectorSpecies<Integer> INT_SPECIES = IntVector.SPECIES_256;
    private static final int LANES = SPECIES.length(); // 8 floats for SPECIES_256
    private static final long LANE_STRIDE_BYTES = (long) LANES * Float.BYTES; // 32 bytes
    private static final ByteOrder NATIVE = ByteOrder.nativeOrder();

    private static final FloatVector ZERO = FloatVector.zero(SPECIES);
    private static final FloatVector HALF = FloatVector.broadcast(SPECIES, 0.5f);
    private static final FloatVector NEG_HALF = FloatVector.broadcast(SPECIES, -0.5f);
    private static final FloatVector ONE = FloatVector.broadcast(SPECIES, 1.0f);
    private static final FloatVector NEG_TWO = FloatVector.broadcast(SPECIES, -2.0f);
    private static final FloatVector INV_SQRT_2PI = FloatVector.broadcast(SPECIES, 0.3989422804014327f);
    private static final FloatVector INV_2P24 = FloatVector.broadcast(SPECIES, 1.0f / 16777216.0f);
    private static final IntVector INT_ZERO = IntVector.zero(INT_SPECIES);

    // Inline math constants for compact, zero-boxing L1-tiled AVX2 kernel loops
    private static final FloatVector EXP_MIN = FloatVector.broadcast(SPECIES, -87.3f);
    private static final FloatVector EXP_MAX = FloatVector.broadcast(SPECIES, 88.3762626647949f);
    private static final FloatVector LOG2E = FloatVector.broadcast(SPECIES, 1.4426950408889634f);
    private static final FloatVector MAGIC_ROUND = FloatVector.broadcast(SPECIES, 12582912.0f);
    private static final IntVector MAGIC_ROUND_BITS = IntVector.broadcast(INT_SPECIES, 0x4B400000);
    private static final IntVector EXP_BIAS = IntVector.broadcast(INT_SPECIES, 127);
    private static final FloatVector LN2_HI = FloatVector.broadcast(SPECIES, 0.693145751953125f);
    private static final FloatVector LN2_LO = FloatVector.broadcast(SPECIES, 1.428606765330187e-6f);
    private static final FloatVector EXP_C2 = FloatVector.broadcast(SPECIES, 0.5f);
    private static final FloatVector EXP_C3 = FloatVector.broadcast(SPECIES, 0.1666666716337204f);
    private static final FloatVector EXP_C4 = FloatVector.broadcast(SPECIES, 0.0416666679084301f);
    private static final FloatVector EXP_C5 = FloatVector.broadcast(SPECIES, 0.008333333767950535f);
    private static final FloatVector EXP_C6 = FloatVector.broadcast(SPECIES, 0.0013888889225199819f);

    private static final FloatVector LN2 = FloatVector.broadcast(SPECIES, 0.6931471805599453f);
    private static final IntVector SQRT2_BITS = IntVector.broadcast(INT_SPECIES, 0x3FB504F3);
    private static final IntVector MANTISSA_MASK = IntVector.broadcast(INT_SPECIES, 0x007FFFFF);
    private static final IntVector ONE_BITS = IntVector.broadcast(INT_SPECIES, 0x3F800000);
    private static final FloatVector LOG_P1 = FloatVector.broadcast(SPECIES, 2.0f);
    private static final FloatVector LOG_P3 = FloatVector.broadcast(SPECIES, 0.6666666865348816f);
    private static final FloatVector LOG_P5 = FloatVector.broadcast(SPECIES, 0.4000000059604645f);
    private static final FloatVector LOG_P7 = FloatVector.broadcast(SPECIES, 0.2857142984867096f);
    private static final FloatVector LOG_P9 = FloatVector.broadcast(SPECIES, 0.2222222238779068f);

    private static final FloatVector CDF_P = FloatVector.broadcast(SPECIES, 0.2316419f);
    private static final FloatVector CDF_B1 = FloatVector.broadcast(SPECIES, 0.319381530f);
    private static final FloatVector CDF_B2 = FloatVector.broadcast(SPECIES, -0.356563782f);
    private static final FloatVector CDF_B3 = FloatVector.broadcast(SPECIES, 1.781477937f);
    private static final FloatVector CDF_B4 = FloatVector.broadcast(SPECIES, -1.821255978f);
    private static final FloatVector CDF_B5 = FloatVector.broadcast(SPECIES, 1.330274429f);

    // L1d-cache-resident off-heap scratch tile (256 floats * 10 arrays = 10 KB/thread, zero GC!)
    private static final int TILE_FLOATS = 256;
    private static final long TILE_BYTES = (long) TILE_FLOATS * Float.BYTES; // 1024 bytes
    private static final ThreadLocal<ScratchTile> SCRATCH = ThreadLocal.withInitial(ScratchTile::new);

    private static final class ScratchTile {
        final MemorySegment d1;
        final MemorySegment d2;
        final MemorySegment vst;
        final MemorySegment sqrtT;
        final MemorySegment negRt;
        final MemorySegment phi1;
        final MemorySegment phi2;
        final MemorySegment nd1;
        final MemorySegment nd2;
        final MemorySegment discK;

        ScratchTile() {
            Arena auto = Arena.ofAuto();
            MemorySegment slab = auto.allocate(TILE_BYTES * 10L, 32L);
            this.d1 = slab.asSlice(TILE_BYTES * 0L, TILE_BYTES);
            this.d2 = slab.asSlice(TILE_BYTES * 1L, TILE_BYTES);
            this.vst = slab.asSlice(TILE_BYTES * 2L, TILE_BYTES);
            this.sqrtT = slab.asSlice(TILE_BYTES * 3L, TILE_BYTES);
            this.negRt = slab.asSlice(TILE_BYTES * 4L, TILE_BYTES);
            this.phi1 = slab.asSlice(TILE_BYTES * 5L, TILE_BYTES);
            this.phi2 = slab.asSlice(TILE_BYTES * 6L, TILE_BYTES);
            this.nd1 = slab.asSlice(TILE_BYTES * 7L, TILE_BYTES);
            this.nd2 = slab.asSlice(TILE_BYTES * 8L, TILE_BYTES);
            this.discK = slab.asSlice(TILE_BYTES * 9L, TILE_BYTES);
        }
    }

    private VectorSimdEngine() {}

    public static int preferredBitWidth() {
        return FloatVector.SPECIES_PREFERRED.vectorBitSize();
    }

    public static int engineBitWidth() {
        return SPECIES.vectorBitSize();
    }

    public static int lanes() {
        return LANES;
    }

    /**
     * Week 2: Parallel element-wise multiplication directly on off-heap segments.
     * Processes 8 floats per 256-bit SIMD instruction.
     */
    public static void elementwiseMul(MemorySegment a, MemorySegment b, MemorySegment out, long count) {
        long fullBytes = (count / LANES) * LANE_STRIDE_BYTES;
        for (long off = 0L; off < fullBytes; off += LANE_STRIDE_BYTES) {
            FloatVector va = FloatVector.fromMemorySegment(SPECIES, a, off, NATIVE);
            FloatVector vb = FloatVector.fromMemorySegment(SPECIES, b, off, NATIVE);
            va.mul(vb).intoMemorySegment(out, off, NATIVE);
        }
        for (long i = (count / LANES) * LANES; i < count; i++) {
            long off = i * Float.BYTES;
            out.set(ValueLayout.JAVA_FLOAT, off,
                    a.get(ValueLayout.JAVA_FLOAT, off) * b.get(ValueLayout.JAVA_FLOAT, off));
        }
    }

    /**
     * Vectorized row-major SGEMM on off-heap MemorySegments using AVX2 FMA:
     *   C = alpha * A(m x k) * B(k x n) + beta * C(m x n)
     */
    public static void sgemm(
            int m, int n, int k,
            float alpha, MemorySegment a, MemorySegment b,
            float beta, MemorySegment c
    ) {
        int vecEnd = SPECIES.loopBound(n);
        for (int i = 0; i < m; i++) {
            long cRowBytes = (long) i * n * Float.BYTES;
            if (beta == 0.0f) {
                for (int j = 0; j < vecEnd; j += LANES) {
                    ZERO.intoMemorySegment(c, cRowBytes + (long) j * Float.BYTES, NATIVE);
                }
                for (int j = vecEnd; j < n; j++) {
                    c.set(ValueLayout.JAVA_FLOAT, cRowBytes + (long) j * Float.BYTES, 0.0f);
                }
            } else if (beta != 1.0f) {
                FloatVector vBeta = FloatVector.broadcast(SPECIES, beta);
                for (int j = 0; j < vecEnd; j += LANES) {
                    long cOff = cRowBytes + (long) j * Float.BYTES;
                    FloatVector vc = FloatVector.fromMemorySegment(SPECIES, c, cOff, NATIVE);
                    vc.mul(vBeta).intoMemorySegment(c, cOff, NATIVE);
                }
                for (int j = vecEnd; j < n; j++) {
                    long cOff = cRowBytes + (long) j * Float.BYTES;
                    c.set(ValueLayout.JAVA_FLOAT, cOff, c.get(ValueLayout.JAVA_FLOAT, cOff) * beta);
                }
            }

            long aRowBytes = (long) i * k * Float.BYTES;
            for (int p = 0; p < k; p++) {
                float aip = alpha * a.get(ValueLayout.JAVA_FLOAT, aRowBytes + (long) p * Float.BYTES);
                FloatVector vAip = FloatVector.broadcast(SPECIES, aip);
                long bRowBytes = (long) p * n * Float.BYTES;
                for (int j = 0; j < vecEnd; j += LANES) {
                    long bOff = bRowBytes + (long) j * Float.BYTES;
                    long cOff = cRowBytes + (long) j * Float.BYTES;
                    FloatVector vb = FloatVector.fromMemorySegment(SPECIES, b, bOff, NATIVE);
                    FloatVector vc = FloatVector.fromMemorySegment(SPECIES, c, cOff, NATIVE);
                    vAip.fma(vb, vc).intoMemorySegment(c, cOff, NATIVE);
                }
                for (int j = vecEnd; j < n; j++) {
                    long bOff = bRowBytes + (long) j * Float.BYTES;
                    long cOff = cRowBytes + (long) j * Float.BYTES;
                    float val = Math.fma(aip, b.get(ValueLayout.JAVA_FLOAT, bOff),
                            c.get(ValueLayout.JAVA_FLOAT, cOff));
                    c.set(ValueLayout.JAVA_FLOAT, cOff, val);
                }
            }
        }
    }

    /**
     * Week 2 &amp; 3: Fully vectorized Black-Scholes European Pricing + Greeks
     * (Delta, Gamma, Vega, Theta) computing 8 derivatives simultaneously in
     * 256-bit hardware AVX2 registers directly from off-heap MemorySegments.
     */
    public static void priceAndGreeks(OptionPortfolioSoA portfolio) {
        priceAndGreeksRange(portfolio, 0, portfolio.count());
    }

    /**
     * Reprices a contiguous slice {@code [start, end)} in off-heap SoA buffers using
     * L1-cache-tiled multi-phase AVX2 kernels so every vector stays inside hardware
     * YMM registers with ZERO heap boxing allocations.
     */
    public static void priceAndGreeksRange(OptionPortfolioSoA p, int start, int end) {
        MemorySegment spotSeg = p.spot();
        MemorySegment strikeSeg = p.strike();
        MemorySegment rateSeg = p.rate();
        MemorySegment volSeg = p.volatility();
        MemorySegment timeSeg = p.timeToExpiry();
        MemorySegment callSeg = p.isCall();

        MemorySegment priceSeg = p.price();
        MemorySegment deltaSeg = p.delta();
        MemorySegment gammaSeg = p.gamma();
        MemorySegment vegaSeg = p.vega();
        MemorySegment thetaSeg = p.theta();

        ScratchTile tile = SCRATCH.get();
        int totalVec = ((end - start) / LANES) * LANES;
        int vecLimit = start + totalVec;

        for (int base = start; base < vecLimit; base += TILE_FLOATS) {
            int count = Math.min(TILE_FLOATS, vecLimit - base);
            long baseByte = (long) base * Float.BYTES;
            long lenBytes = (long) count * Float.BYTES;

            passD1D2(spotSeg, strikeSeg, rateSeg, volSeg, timeSeg, baseByte, lenBytes, tile);
            passExpPdf(tile.d1, tile.phi1, lenBytes);
            passExpPdf(tile.d2, tile.phi2, lenBytes);
            passExpScaled(tile.negRt, strikeSeg, baseByte, tile.discK, lenBytes);
            passNormCdf(tile.d1, tile.phi1, tile.nd1, lenBytes);
            passNormCdf(tile.d2, tile.phi2, tile.nd2, lenBytes);
            passAssembleGreeks(spotSeg, rateSeg, volSeg, callSeg, baseByte, lenBytes, tile,
                    priceSeg, deltaSeg, gammaSeg, vegaSeg, thetaSeg);
        }

        // Scalar tail for any remaining < 8 derivatives
        for (int i = vecLimit; i < end; i++) {
            long off = (long) i * Float.BYTES;
            double s = spotSeg.get(ValueLayout.JAVA_FLOAT, off);
            double k = strikeSeg.get(ValueLayout.JAVA_FLOAT, off);
            double r = rateSeg.get(ValueLayout.JAVA_FLOAT, off);
            double v = volSeg.get(ValueLayout.JAVA_FLOAT, off);
            double t = timeSeg.get(ValueLayout.JAVA_FLOAT, off);
            boolean call = callSeg.get(ValueLayout.JAVA_INT, off) != 0;

            double sqrtT = Math.sqrt(t);
            double volSqrtT = v * sqrtT;
            double d1 = (Math.log(s / k) + (r + 0.5 * v * v) * t) / volSqrtT;
            double d2 = d1 - volSqrtT;
            double phi1 = 0.3989422804014327 * Math.exp(-0.5 * d1 * d1);
            double nd1 = ScalarBaselineEngine.normCdf(d1);
            double nd2 = ScalarBaselineEngine.normCdf(d2);
            double discK = k * Math.exp(-r * t);
            double callPrice = s * nd1 - discK * nd2;
            double thetaLead = -(s * phi1 * v) / (2.0 * sqrtT);

            priceSeg.set(ValueLayout.JAVA_FLOAT, off, (float) (call ? callPrice : (callPrice - s + discK)));
            deltaSeg.set(ValueLayout.JAVA_FLOAT, off, (float) (call ? nd1 : (nd1 - 1.0)));
            gammaSeg.set(ValueLayout.JAVA_FLOAT, off, (float) (phi1 / (s * volSqrtT)));
            vegaSeg.set(ValueLayout.JAVA_FLOAT, off, (float) (s * phi1 * sqrtT));
            thetaSeg.set(ValueLayout.JAVA_FLOAT, off, (float) (call
                    ? (thetaLead - r * discK * nd2)
                    : (thetaLead + r * discK * (1.0 - nd2))));
        }
    }

    private static void passD1D2(
            MemorySegment spotSeg, MemorySegment strikeSeg, MemorySegment rateSeg,
            MemorySegment volSeg, MemorySegment timeSeg, long baseByte, long lenBytes, ScratchTile tile
    ) {
        MemorySegment d1Out = tile.d1;
        MemorySegment d2Out = tile.d2;
        MemorySegment vstOut = tile.vst;
        MemorySegment sqrtTOut = tile.sqrtT;
        MemorySegment negRtOut = tile.negRt;
        for (long tOff = 0L; tOff < lenBytes; tOff += LANE_STRIDE_BYTES) {
            long off = baseByte + tOff;
            FloatVector s = FloatVector.fromMemorySegment(SPECIES, spotSeg, off, NATIVE);
            FloatVector k = FloatVector.fromMemorySegment(SPECIES, strikeSeg, off, NATIVE);
            FloatVector r = FloatVector.fromMemorySegment(SPECIES, rateSeg, off, NATIVE);
            FloatVector v = FloatVector.fromMemorySegment(SPECIES, volSeg, off, NATIVE);
            FloatVector t = FloatVector.fromMemorySegment(SPECIES, timeSeg, off, NATIVE);

            // Branchless vectorized ln(S/K)
            IntVector bits = s.div(k).reinterpretAsInts();
            IntVector e = bits.lanewise(VectorOperators.LSHR, 23).sub(EXP_BIAS);
            IntVector mBits = bits.and(MANTISSA_MASK).or(ONE_BITS);
            IntVector inc = SQRT2_BITS.sub(mBits).lanewise(VectorOperators.LSHR, 31);
            FloatVector m = mBits.sub(inc.lanewise(VectorOperators.LSHL, 23)).reinterpretAsFloats();
            FloatVector ef = (FloatVector) e.add(inc).convertShape(VectorOperators.I2F, SPECIES, 0);
            FloatVector z = m.sub(ONE).div(m.add(ONE));
            FloatVector u = z.mul(z);
            FloatVector logSK = u.fma(LOG_P9, LOG_P7).fma(u, LOG_P5).fma(u, LOG_P3).fma(u, LOG_P1);
            logSK = ef.fma(LN2, z.mul(logSK));

            FloatVector sqrtT = t.sqrt();
            FloatVector vst = v.mul(sqrtT);
            FloatVector d1 = v.mul(v).fma(HALF, r).fma(t, logSK).div(vst);

            d1.intoMemorySegment(d1Out, tOff, NATIVE);
            d1.sub(vst).intoMemorySegment(d2Out, tOff, NATIVE);
            vst.intoMemorySegment(vstOut, tOff, NATIVE);
            sqrtT.intoMemorySegment(sqrtTOut, tOff, NATIVE);
            r.neg().mul(t).intoMemorySegment(negRtOut, tOff, NATIVE);
        }
    }

    private static void passExpPdf(MemorySegment dSeg, MemorySegment phiOut, long lenBytes) {
        for (long tOff = 0L; tOff < lenBytes; tOff += LANE_STRIDE_BYTES) {
            FloatVector d = FloatVector.fromMemorySegment(SPECIES, dSeg, tOff, NATIVE);
            FloatVector x = d.mul(d).mul(NEG_HALF).max(EXP_MIN).min(EXP_MAX);
            FloatVector yb = x.mul(LOG2E).add(MAGIC_ROUND);
            FloatVector kf = yb.sub(MAGIC_ROUND);
            IntVector ki = yb.reinterpretAsInts().sub(MAGIC_ROUND_BITS);
            FloatVector r = kf.neg().fma(LN2_LO, kf.neg().fma(LN2_HI, x));
            FloatVector poly = r.fma(EXP_C6, EXP_C5).fma(r, EXP_C4).fma(r, EXP_C3).fma(r, EXP_C2).fma(r, ONE).fma(r, ONE);
            FloatVector scale = ki.add(EXP_BIAS).lanewise(VectorOperators.LSHL, 23).reinterpretAsFloats();
            poly.mul(scale).mul(INV_SQRT_2PI).intoMemorySegment(phiOut, tOff, NATIVE);
        }
    }

    private static void passExpScaled(
            MemorySegment negRtSeg, MemorySegment strikeSeg, long baseByte, MemorySegment discKOut, long lenBytes
    ) {
        for (long tOff = 0L; tOff < lenBytes; tOff += LANE_STRIDE_BYTES) {
            FloatVector x = FloatVector.fromMemorySegment(SPECIES, negRtSeg, tOff, NATIVE).max(EXP_MIN).min(EXP_MAX);
            FloatVector k = FloatVector.fromMemorySegment(SPECIES, strikeSeg, baseByte + tOff, NATIVE);
            FloatVector yb = x.mul(LOG2E).add(MAGIC_ROUND);
            FloatVector kf = yb.sub(MAGIC_ROUND);
            IntVector ki = yb.reinterpretAsInts().sub(MAGIC_ROUND_BITS);
            FloatVector r = kf.neg().fma(LN2_LO, kf.neg().fma(LN2_HI, x));
            FloatVector poly = r.fma(EXP_C6, EXP_C5).fma(r, EXP_C4).fma(r, EXP_C3).fma(r, EXP_C2).fma(r, ONE).fma(r, ONE);
            FloatVector scale = ki.add(EXP_BIAS).lanewise(VectorOperators.LSHL, 23).reinterpretAsFloats();
            poly.mul(scale).mul(k).intoMemorySegment(discKOut, tOff, NATIVE);
        }
    }

    private static void passNormCdf(
            MemorySegment dSeg, MemorySegment phiSeg, MemorySegment ndOut, long lenBytes
    ) {
        for (long tOff = 0L; tOff < lenBytes; tOff += LANE_STRIDE_BYTES) {
            FloatVector x = FloatVector.fromMemorySegment(SPECIES, dSeg, tOff, NATIVE);
            FloatVector phi = FloatVector.fromMemorySegment(SPECIES, phiSeg, tOff, NATIVE);
            FloatVector a = x.abs();
            FloatVector t = ONE.div(a.fma(CDF_P, ONE));
            FloatVector poly = t.fma(CDF_B5, CDF_B4).fma(t, CDF_B3).fma(t, CDF_B2).fma(t, CDF_B1).mul(t);
            FloatVector tail = phi.mul(poly);
            tail.blend(ONE.sub(tail), x.compare(VectorOperators.GE, ZERO)).intoMemorySegment(ndOut, tOff, NATIVE);
        }
    }

    private static void passAssembleGreeks(
            MemorySegment spotSeg, MemorySegment rateSeg, MemorySegment volSeg, MemorySegment callSeg,
            long baseByte, long lenBytes, ScratchTile tile,
            MemorySegment priceSeg, MemorySegment deltaSeg, MemorySegment gammaSeg,
            MemorySegment vegaSeg, MemorySegment thetaSeg
    ) {
        MemorySegment nd1Seg = tile.nd1;
        MemorySegment nd2Seg = tile.nd2;
        MemorySegment phi1Seg = tile.phi1;
        MemorySegment vstSeg = tile.vst;
        MemorySegment sqrtTSeg = tile.sqrtT;
        MemorySegment discKSeg = tile.discK;
        for (long tOff = 0L; tOff < lenBytes; tOff += LANE_STRIDE_BYTES) {
            long off = baseByte + tOff;
            FloatVector s = FloatVector.fromMemorySegment(SPECIES, spotSeg, off, NATIVE);
            FloatVector r = FloatVector.fromMemorySegment(SPECIES, rateSeg, off, NATIVE);
            FloatVector v = FloatVector.fromMemorySegment(SPECIES, volSeg, off, NATIVE);
            IntVector callBits = IntVector.fromMemorySegment(INT_SPECIES, callSeg, off, NATIVE);
            VectorMask<Float> isCallMask = callBits.compare(VectorOperators.NE, INT_ZERO).cast(SPECIES);

            FloatVector nd1 = FloatVector.fromMemorySegment(SPECIES, nd1Seg, tOff, NATIVE);
            FloatVector nd2 = FloatVector.fromMemorySegment(SPECIES, nd2Seg, tOff, NATIVE);
            FloatVector phi1 = FloatVector.fromMemorySegment(SPECIES, phi1Seg, tOff, NATIVE);
            FloatVector vst = FloatVector.fromMemorySegment(SPECIES, vstSeg, tOff, NATIVE);
            FloatVector sqrtT = FloatVector.fromMemorySegment(SPECIES, sqrtTSeg, tOff, NATIVE);
            FloatVector discK = FloatVector.fromMemorySegment(SPECIES, discKSeg, tOff, NATIVE);

            FloatVector sPhi1 = s.mul(phi1);
            FloatVector callPrice = s.mul(nd1).sub(discK.mul(nd2));
            callPrice.sub(s).add(discK).blend(callPrice, isCallMask).intoMemorySegment(priceSeg, off, NATIVE);
            nd1.sub(ONE).blend(nd1, isCallMask).intoMemorySegment(deltaSeg, off, NATIVE);
            phi1.div(s.mul(vst)).intoMemorySegment(gammaSeg, off, NATIVE);
            sPhi1.mul(sqrtT).intoMemorySegment(vegaSeg, off, NATIVE);

            FloatVector thetaLead = sPhi1.mul(v).mul(NEG_HALF).div(sqrtT);
            FloatVector rDiscK = r.mul(discK);
            rDiscK.fma(ONE.sub(nd2), thetaLead)
                    .blend(rDiscK.neg().fma(nd2, thetaLead), isCallMask)
                    .intoMemorySegment(thetaSeg, off, NATIVE);
        }
    }

    /**
     * Vectorized antithetic Monte Carlo European Option pricing using 8 parallel
     * AVX2 xoshiro128+ PRNG streams per option and SIMD Box-Muller transforms.
     */
    public static void priceMonteCarlo(
            OptionPortfolioSoA p, int nPaths, long seed, MemorySegment outPrice
    ) {
        int nOptions = p.count();
        MemorySegment spotSeg = p.spot();
        MemorySegment strikeSeg = p.strike();
        MemorySegment rateSeg = p.rate();
        MemorySegment volSeg = p.volatility();
        MemorySegment timeSeg = p.timeToExpiry();
        MemorySegment callSeg = p.isCall();

        // Each SIMD iteration generates 8 lanes * 2 antithetic paths = 16 paths!
        int simdIters = Math.max(1, (nPaths + 15) / 16);
        float invTotalPaths = 1.0f / (simdIters * 16.0f);

        int[] initS0 = new int[LANES];
        int[] initS1 = new int[LANES];
        int[] initS2 = new int[LANES];
        int[] initS3 = new int[LANES];

        for (int i = 0; i < nOptions; i++) {
            long off = (long) i * Float.BYTES;
            float s = spotSeg.get(ValueLayout.JAVA_FLOAT, off);
            float k = strikeSeg.get(ValueLayout.JAVA_FLOAT, off);
            float r = rateSeg.get(ValueLayout.JAVA_FLOAT, off);
            float v = volSeg.get(ValueLayout.JAVA_FLOAT, off);
            float t = timeSeg.get(ValueLayout.JAVA_FLOAT, off);
            boolean call = callSeg.get(ValueLayout.JAVA_INT, off) != 0;

            FloatVector vS = FloatVector.broadcast(SPECIES, s);
            FloatVector vK = FloatVector.broadcast(SPECIES, k);
            FloatVector vDrift = FloatVector.broadcast(SPECIES, (float) ((r - 0.5 * v * v) * t));
            FloatVector vDiff = FloatVector.broadcast(SPECIES, (float) (v * Math.sqrt(t)));
            float disc = (float) Math.exp(-r * t);

            // Seed 8 independent xoshiro128+ streams for this option
            long base = seed + (long) i * 0x9e3779b97f4a7c15L;
            for (int lane = 0; lane < LANES; lane++) {
                long sm = base + (long) lane * 0x6a09e667f3bcc908L;
                long a = splitMix64(sm);
                long b = splitMix64(sm + 0x9e3779b97f4a7c15L);
                initS0[lane] = (int) a;
                initS1[lane] = (int) (a >>> 32);
                initS2[lane] = (int) b;
                initS3[lane] = (int) (b >>> 32);
            }
            IntVector s0 = IntVector.fromArray(INT_SPECIES, initS0, 0);
            IntVector s1 = IntVector.fromArray(INT_SPECIES, initS1, 0);
            IntVector s2 = IntVector.fromArray(INT_SPECIES, initS2, 0);
            IntVector s3 = IntVector.fromArray(INT_SPECIES, initS3, 0);

            FloatVector sumPayoff = ZERO;
            for (int it = 0; it < simdIters; it++) {
                // Step 1: u1 in (0, 1)
                IntVector r1 = s0.add(s3);
                IntVector t1 = s1.lanewise(VectorOperators.LSHL, 9);
                s2 = s2.lanewise(VectorOperators.XOR, s0);
                s3 = s3.lanewise(VectorOperators.XOR, s1);
                s1 = s1.lanewise(VectorOperators.XOR, s2);
                s0 = s0.lanewise(VectorOperators.XOR, s3);
                s2 = s2.lanewise(VectorOperators.XOR, t1);
                s3 = s3.lanewise(VectorOperators.ROL, 11);
                FloatVector u1 = ((FloatVector) r1.lanewise(VectorOperators.LSHR, 8)
                        .convertShape(VectorOperators.I2F, SPECIES, 0)).add(HALF).mul(INV_2P24);

                // Step 2: u2 in (0, 1)
                IntVector r2 = s0.add(s3);
                IntVector t2 = s1.lanewise(VectorOperators.LSHL, 9);
                s2 = s2.lanewise(VectorOperators.XOR, s0);
                s3 = s3.lanewise(VectorOperators.XOR, s1);
                s1 = s1.lanewise(VectorOperators.XOR, s2);
                s0 = s0.lanewise(VectorOperators.XOR, s3);
                s2 = s2.lanewise(VectorOperators.XOR, t2);
                s3 = s3.lanewise(VectorOperators.ROL, 11);
                FloatVector u2 = ((FloatVector) r2.lanewise(VectorOperators.LSHR, 8)
                        .convertShape(VectorOperators.I2F, SPECIES, 0)).add(HALF).mul(INV_2P24);

                // Vectorized Box-Muller -> z = sqrt(-2 ln u1) * cos(2 pi u2)
                FloatVector radius = FastMathSimd.log(u1).mul(NEG_TWO).sqrt();
                FloatVector z = radius.mul(FastMathSimd.cosTwoPi(u2));
                FloatVector diffZ = vDiff.mul(z);

                FloatVector stPos = vS.mul(FastMathSimd.exp(vDrift.add(diffZ)));
                FloatVector stNeg = vS.mul(FastMathSimd.exp(vDrift.sub(diffZ)));

                FloatVector payPos = call ? stPos.sub(vK).max(ZERO) : vK.sub(stPos).max(ZERO);
                FloatVector payNeg = call ? stNeg.sub(vK).max(ZERO) : vK.sub(stNeg).max(ZERO);
                sumPayoff = sumPayoff.add(payPos).add(payNeg);
            }

            float total = sumPayoff.reduceLanes(VectorOperators.ADD);
            outPrice.set(ValueLayout.JAVA_FLOAT, off, disc * total * invTotalPaths);
        }
    }

    private static long splitMix64(long z) {
        z += 0x9e3779b97f4a7c15L;
        z = (z ^ (z >>> 30)) * 0xbf58476d1ce4e5b9L;
        z = (z ^ (z >>> 27)) * 0x94d049bb133111ebL;
        return z ^ (z >>> 31);
    }
}
