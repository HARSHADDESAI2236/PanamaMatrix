package com.panamamatrix.memory;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.SplittableRandom;

/**
 * Struct-of-Arrays (SoA) off-heap storage for a portfolio of options/derivatives.
 *
 * All arrays are contiguous, 32-byte AVX2 aligned, and padded to a multiple of
 * 8 elements so FloatVector.SPECIES_256 loads/stores operate cleanly without
 * branchy masking or heap object creation.
 */
public final class OptionPortfolioSoA implements AutoCloseable {

    private final ForeignMemoryManager memory;
    private final boolean ownsMemory;
    private final int count;
    private final int paddedCount;

    // Input feature vectors (off-heap)
    private final MemorySegment spot;
    private final MemorySegment strike;
    private final MemorySegment rate;
    private final MemorySegment volatility;
    private final MemorySegment timeToExpiry;
    private final MemorySegment isCall;

    // Output pricing & Greeks vectors (off-heap)
    private final MemorySegment price;
    private final MemorySegment delta;
    private final MemorySegment gamma;
    private final MemorySegment vega;
    private final MemorySegment theta;

    private OptionPortfolioSoA(ForeignMemoryManager memory, boolean ownsMemory, int count) {
        if (count < 0) {
            throw new IllegalArgumentException("count must be >= 0: " + count);
        }
        this.memory = memory;
        this.ownsMemory = ownsMemory;
        this.count = count;
        this.paddedCount = (int) ForeignMemoryManager.roundUpToSimdWidth(count);

        this.spot = memory.allocateFloats(paddedCount);
        this.strike = memory.allocateFloats(paddedCount);
        this.rate = memory.allocateFloats(paddedCount);
        this.volatility = memory.allocateFloats(paddedCount);
        this.timeToExpiry = memory.allocateFloats(paddedCount);
        this.isCall = memory.allocateInts(paddedCount);

        this.price = memory.allocateFloats(paddedCount);
        this.delta = memory.allocateFloats(paddedCount);
        this.gamma = memory.allocateFloats(paddedCount);
        this.vega = memory.allocateFloats(paddedCount);
        this.theta = memory.allocateFloats(paddedCount);
    }

    public static OptionPortfolioSoA allocate(int count) {
        return new OptionPortfolioSoA(
                ForeignMemoryManager.confined("portfolio-" + count), true, count);
    }

    public static OptionPortfolioSoA allocateShared(int count) {
        return new OptionPortfolioSoA(
                ForeignMemoryManager.shared("portfolio-shared-" + count), true, count);
    }

    public static OptionPortfolioSoA allocateIn(ForeignMemoryManager memory, int count) {
        return new OptionPortfolioSoA(memory, false, count);
    }

    /**
     * Generates a realistic institutional derivatives desk portfolio directly in
     * off-heap memory with deterministic seeding (half calls, half puts).
     */
    public static OptionPortfolioSoA generateSynthetic(int count, long seed, boolean shared) {
        OptionPortfolioSoA p = shared ? allocateShared(count) : allocate(count);
        SplittableRandom rng = new SplittableRandom(seed);
        for (int i = 0; i < count; i++) {
            float s = 25.0f + (float) (rng.nextDouble() * 475.0);           // $25 .. $500
            float moneyness = 0.72f + (float) (rng.nextDouble() * 0.56);    // 72% .. 128%
            float k = s * moneyness;
            float r = 0.01f + (float) (rng.nextDouble() * 0.055);           // 1% .. 6.5%
            float v = 0.12f + (float) (rng.nextDouble() * 0.48);            // 12% .. 60%
            float t = 0.05f + (float) (rng.nextDouble() * 2.95);            // ~18 days .. 3 yrs
            int call = (i & 1) == 0 ? 1 : 0;

            long fOff = (long) i * Float.BYTES;
            p.spot.set(ValueLayout.JAVA_FLOAT, fOff, s);
            p.strike.set(ValueLayout.JAVA_FLOAT, fOff, k);
            p.rate.set(ValueLayout.JAVA_FLOAT, fOff, r);
            p.volatility.set(ValueLayout.JAVA_FLOAT, fOff, v);
            p.timeToExpiry.set(ValueLayout.JAVA_FLOAT, fOff, t);
            p.isCall.set(ValueLayout.JAVA_INT, (long) i * Integer.BYTES, call);
        }
        // Populate padding lanes with safe neutral values (avoids NaN/Inf in full-vector tails)
        for (int i = count; i < p.paddedCount; i++) {
            long fOff = (long) i * Float.BYTES;
            p.spot.set(ValueLayout.JAVA_FLOAT, fOff, 100.0f);
            p.strike.set(ValueLayout.JAVA_FLOAT, fOff, 100.0f);
            p.rate.set(ValueLayout.JAVA_FLOAT, fOff, 0.05f);
            p.volatility.set(ValueLayout.JAVA_FLOAT, fOff, 0.20f);
            p.timeToExpiry.set(ValueLayout.JAVA_FLOAT, fOff, 1.0f);
            p.isCall.set(ValueLayout.JAVA_INT, (long) i * Integer.BYTES, 1);
        }
        return p;
    }

    public int count() { return count; }
    public int paddedCount() { return paddedCount; }
    public long totalOffHeapBytes() { return memory.allocatedBytes(); }

    public MemorySegment spot() { return spot; }
    public MemorySegment strike() { return strike; }
    public MemorySegment rate() { return rate; }
    public MemorySegment volatility() { return volatility; }
    public MemorySegment timeToExpiry() { return timeToExpiry; }
    public MemorySegment isCall() { return isCall; }

    public MemorySegment price() { return price; }
    public MemorySegment delta() { return delta; }
    public MemorySegment gamma() { return gamma; }
    public MemorySegment vega() { return vega; }
    public MemorySegment theta() { return theta; }

    /** Updates spot price in-place (zero allocation) from a live market data tick. */
    public void updateSpotInPlace(int index, float newSpot) {
        if (index >= 0 && index < count && newSpot > 0.0f) {
            spot.set(ValueLayout.JAVA_FLOAT, (long) index * Float.BYTES, newSpot);
        }
    }

    /** Clears all output buffers to zero without touching the JVM heap. */
    public void clearOutputs() {
        price.fill((byte) 0);
        delta.fill((byte) 0);
        gamma.fill((byte) 0);
        vega.fill((byte) 0);
        theta.fill((byte) 0);
    }

    public float[] copySpotToHeap() { return toFloatArray(spot); }
    public float[] copyStrikeToHeap() { return toFloatArray(strike); }
    public float[] copyRateToHeap() { return toFloatArray(rate); }
    public float[] copyVolatilityToHeap() { return toFloatArray(volatility); }
    public float[] copyTimeToExpiryToHeap() { return toFloatArray(timeToExpiry); }
    public float[] copyPriceToHeap() { return toFloatArray(price); }
    public float[] copyDeltaToHeap() { return toFloatArray(delta); }
    public float[] copyGammaToHeap() { return toFloatArray(gamma); }
    public float[] copyVegaToHeap() { return toFloatArray(vega); }
    public float[] copyThetaToHeap() { return toFloatArray(theta); }

    public int[] copyIsCallToHeap() {
        int[] out = new int[count];
        MemorySegment.copy(isCall, ValueLayout.JAVA_INT, 0L, out, 0, count);
        return out;
    }

    private float[] toFloatArray(MemorySegment seg) {
        float[] out = new float[count];
        MemorySegment.copy(seg, ValueLayout.JAVA_FLOAT, 0L, out, 0, count);
        return out;
    }

    /** Computes total portfolio notional risk sums across all derivatives off-heap. */
    public PortfolioSummary summarizeRisk() {
        double sumPrice = 0.0;
        double sumDelta = 0.0;
        double sumGamma = 0.0;
        double sumVega = 0.0;
        double sumTheta = 0.0;
        for (int i = 0; i < count; i++) {
            long off = (long) i * Float.BYTES;
            sumPrice += price.get(ValueLayout.JAVA_FLOAT, off);
            sumDelta += delta.get(ValueLayout.JAVA_FLOAT, off);
            sumGamma += gamma.get(ValueLayout.JAVA_FLOAT, off);
            sumVega += vega.get(ValueLayout.JAVA_FLOAT, off);
            sumTheta += theta.get(ValueLayout.JAVA_FLOAT, off);
        }
        return new PortfolioSummary(count, sumPrice, sumDelta, sumGamma, sumVega, sumTheta);
    }

    public record PortfolioSummary(
            int count,
            double totalPrice,
            double netDelta,
            double totalGamma,
            double totalVega,
            double totalThetaAnnual
    ) {
        public double totalVegaPer1Pct() { return totalVega * 0.01; }
        public double totalThetaPerDay() { return totalThetaAnnual / 365.0; }
    }

    @Override
    public void close() {
        if (ownsMemory) {
            memory.close();
        }
    }
}
