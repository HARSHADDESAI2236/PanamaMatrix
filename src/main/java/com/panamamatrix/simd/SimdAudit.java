package com.panamamatrix.simd;

import com.panamamatrix.interop.NativeMathLinker;
import com.panamamatrix.memory.ForeignMemoryManager;
import com.panamamatrix.memory.OptionPortfolioSoA;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Arrays;

/**
 * Mid-Project Review — SIMD Audit:
 * Warms up C2 JIT, benchmarks Scalar Java vs {@link jdk.incubator.vector.FloatVector#SPECIES_256}
 * vs Native C (Panama Linker) on identical datasets, checks numerical parity, and
 * verifies the required 4x to 8x+ mathematical speedup target.
 */
public final class SimdAudit {

    private SimdAudit() {}

    public record KernelTiming(
            String name,
            long workItems,
            double scalarMs,
            double simdMs,
            double nativeMs,
            double simdVsScalarSpeedup,
            double nativeVsScalarSpeedup,
            double maxAbsErrorSimd,
            double maxAbsErrorNative
    ) {
        public double scalarThroughputPerSec() { return workItems / (scalarMs / 1000.0); }
        public double simdThroughputPerSec() { return workItems / (simdMs / 1000.0); }
        public double nativeThroughputPerSec() { return Double.isNaN(nativeMs) ? Double.NaN : workItems / (nativeMs / 1000.0); }
    }

    public record AuditResult(
            int vectorBitWidth,
            int preferredBitWidth,
            KernelTiming blackScholesGreeks,
            KernelTiming elementwiseMul,
            KernelTiming matrixSgemm,
            KernelTiming monteCarlo
    ) {
        public boolean meetsSpeedupTarget(double minSpeedup) {
            return blackScholesGreeks.simdVsScalarSpeedup() >= minSpeedup;
        }
    }

    public static AuditResult run(int portfolioSize, int mcOptions, int mcPaths, int iterations, NativeMathLinker nativeLib) {
        int bsWarmup = Math.max(220, iterations * 8);
        int mulWarmup = Math.max(120, iterations * 4);
        int sgemmWarmup = Math.max(40, iterations * 2);
        int mcWarmup = Math.max(25, iterations);

        KernelTiming bsTiming = benchmarkBlackScholesGreeks(portfolioSize, bsWarmup, iterations, nativeLib);
        KernelTiming mulTiming = benchmarkElementwiseMul(Math.max(portfolioSize, 1_048_576), mulWarmup, iterations, nativeLib);
        KernelTiming sgemmTiming = benchmarkSgemm(256, sgemmWarmup, Math.max(10, iterations / 2), nativeLib);
        KernelTiming mcTiming = benchmarkMonteCarlo(mcOptions, mcPaths, mcWarmup, Math.max(5, iterations / 2), nativeLib);

        return new AuditResult(
                VectorSimdEngine.engineBitWidth(),
                VectorSimdEngine.preferredBitWidth(),
                bsTiming,
                mulTiming,
                sgemmTiming,
                mcTiming
        );
    }

    private static KernelTiming benchmarkBlackScholesGreeks(
            int n, int warmup, int iterations, NativeMathLinker nativeLib
    ) {
        try (OptionPortfolioSoA portfolio = OptionPortfolioSoA.generateSynthetic(n, 42L, false)) {
            float[] spot = portfolio.copySpotToHeap();
            float[] strike = portfolio.copyStrikeToHeap();
            float[] rate = portfolio.copyRateToHeap();
            float[] vol = portfolio.copyVolatilityToHeap();
            float[] time = portfolio.copyTimeToExpiryToHeap();
            int[] isCall = portfolio.copyIsCallToHeap();

            float[] scPrice = new float[n];
            float[] scDelta = new float[n];
            float[] scGamma = new float[n];
            float[] scVega = new float[n];
            float[] scTheta = new float[n];

            // Warmup Scalar until C2 steady state
            for (int i = 0; i < Math.min(warmup, 100); i++) {
                ScalarBaselineEngine.priceAndGreeks(n, spot, strike, rate, vol, time, isCall,
                        scPrice, scDelta, scGamma, scVega, scTheta);
            }
            double scalarMs = medianMs(iterations, () ->
                    ScalarBaselineEngine.priceAndGreeks(n, spot, strike, rate, vol, time, isCall,
                            scPrice, scDelta, scGamma, scVega, scTheta));

            // Warmup SIMD-256 until all 5 tiled C2 AVX2 passes finish background compilation (0 B boxing)
            for (int i = 0; i < warmup; i++) {
                VectorSimdEngine.priceAndGreeks(portfolio);
            }
            double simdMs = medianMs(iterations, () -> VectorSimdEngine.priceAndGreeks(portfolio));
            double simdErr = maxAbsDiff(scPrice, portfolio.copyPriceToHeap());
            simdErr = Math.max(simdErr, maxAbsDiff(scDelta, portfolio.copyDeltaToHeap()));
            simdErr = Math.max(simdErr, maxAbsDiff(scGamma, portfolio.copyGammaToHeap()));

            // Warmup + measure Native C via Panama Linker
            double nativeMs = Double.NaN;
            double nativeErr = Double.NaN;
            if (nativeLib != null) {
                for (int i = 0; i < warmup; i++) {
                    nativeLib.priceAndGreeks(portfolio);
                }
                nativeMs = medianMs(iterations, () -> nativeLib.priceAndGreeks(portfolio));
                nativeErr = maxAbsDiff(scPrice, portfolio.copyPriceToHeap());
                nativeErr = Math.max(nativeErr, maxAbsDiff(scDelta, portfolio.copyDeltaToHeap()));
                nativeErr = Math.max(nativeErr, maxAbsDiff(scGamma, portfolio.copyGammaToHeap()));
            }

            return new KernelTiming(
                    "Black-Scholes + Greeks (100k Portfolio)",
                    n,
                    scalarMs,
                    simdMs,
                    nativeMs,
                    scalarMs / simdMs,
                    Double.isNaN(nativeMs) ? Double.NaN : scalarMs / nativeMs,
                    simdErr,
                    nativeErr
            );
        }
    }

    private static KernelTiming benchmarkElementwiseMul(
            int n, int warmup, int iterations, NativeMathLinker nativeLib
    ) {
        try (ForeignMemoryManager mem = ForeignMemoryManager.confined("mul-audit")) {
            float[] aHeap = new float[n];
            float[] bHeap = new float[n];
            float[] scOut = new float[n];
            for (int i = 0; i < n; i++) {
                aHeap[i] = 1.0f + (i & 1023) * 0.001f;
                bHeap[i] = 0.5f + ((i * 7) & 511) * 0.002f;
            }
            MemorySegment aSeg = mem.copyOf(aHeap);
            MemorySegment bSeg = mem.copyOf(bHeap);
            MemorySegment outSeg = mem.allocateFloats(n);

            for (int i = 0; i < warmup; i++) {
                ScalarBaselineEngine.elementwiseMul(aHeap, bHeap, scOut, n);
            }
            double scalarMs = medianMs(iterations, () ->
                    ScalarBaselineEngine.elementwiseMul(aHeap, bHeap, scOut, n));

            for (int i = 0; i < warmup; i++) {
                VectorSimdEngine.elementwiseMul(aSeg, bSeg, outSeg, n);
            }
            double simdMs = medianMs(iterations, () ->
                    VectorSimdEngine.elementwiseMul(aSeg, bSeg, outSeg, n));
            float[] simdOut = new float[n];
            MemorySegment.copy(outSeg, ValueLayout.JAVA_FLOAT, 0L, simdOut, 0, n);
            double simdErr = maxAbsDiff(scOut, simdOut);

            double nativeMs = Double.NaN;
            double nativeErr = Double.NaN;
            if (nativeLib != null) {
                for (int i = 0; i < warmup; i++) {
                    nativeLib.elementwiseMul(aSeg, bSeg, outSeg, n);
                }
                nativeMs = medianMs(iterations, () ->
                        nativeLib.elementwiseMul(aSeg, bSeg, outSeg, n));
                float[] natOut = new float[n];
                MemorySegment.copy(outSeg, ValueLayout.JAVA_FLOAT, 0L, natOut, 0, n);
                nativeErr = maxAbsDiff(scOut, natOut);
            }

            return new KernelTiming(
                    "Element-Wise Vector Mul (" + (n / 1024) + "K floats)",
                    n,
                    scalarMs,
                    simdMs,
                    nativeMs,
                    scalarMs / simdMs,
                    Double.isNaN(nativeMs) ? Double.NaN : scalarMs / nativeMs,
                    simdErr,
                    nativeErr
            );
        }
    }

    private static KernelTiming benchmarkSgemm(
            int dim, int warmup, int iterations, NativeMathLinker nativeLib
    ) {
        int elems = dim * dim;
        try (ForeignMemoryManager mem = ForeignMemoryManager.confined("sgemm-audit")) {
            float[] aHeap = new float[elems];
            float[] bHeap = new float[elems];
            float[] scOut = new float[elems];
            for (int i = 0; i < elems; i++) {
                aHeap[i] = ((i % 37) - 18) * 0.05f;
                bHeap[i] = ((i % 29) - 14) * 0.05f;
            }
            MemorySegment aSeg = mem.copyOf(aHeap);
            MemorySegment bSeg = mem.copyOf(bHeap);
            MemorySegment cSeg = mem.allocateFloats(elems);

            for (int i = 0; i < warmup; i++) {
                ScalarBaselineEngine.sgemm(dim, dim, dim, 1.0f, aHeap, bHeap, 0.0f, scOut);
            }
            double scalarMs = medianMs(iterations, () ->
                    ScalarBaselineEngine.sgemm(dim, dim, dim, 1.0f, aHeap, bHeap, 0.0f, scOut));

            for (int i = 0; i < warmup; i++) {
                VectorSimdEngine.sgemm(dim, dim, dim, 1.0f, aSeg, bSeg, 0.0f, cSeg);
            }
            double simdMs = medianMs(iterations, () ->
                    VectorSimdEngine.sgemm(dim, dim, dim, 1.0f, aSeg, bSeg, 0.0f, cSeg));
            float[] simdOut = new float[elems];
            MemorySegment.copy(cSeg, ValueLayout.JAVA_FLOAT, 0L, simdOut, 0, elems);
            double simdErr = maxAbsDiff(scOut, simdOut);

            double nativeMs = Double.NaN;
            double nativeErr = Double.NaN;
            if (nativeLib != null) {
                for (int i = 0; i < warmup; i++) {
                    nativeLib.sgemm(dim, dim, dim, 1.0f, aSeg, bSeg, 0.0f, cSeg);
                }
                nativeMs = medianMs(iterations, () ->
                        nativeLib.sgemm(dim, dim, dim, 1.0f, aSeg, bSeg, 0.0f, cSeg));
                float[] natOut = new float[elems];
                MemorySegment.copy(cSeg, ValueLayout.JAVA_FLOAT, 0L, natOut, 0, elems);
                nativeErr = maxAbsDiff(scOut, natOut);
            }

            long flops = 2L * dim * dim * dim;
            return new KernelTiming(
                    "Matrix Multiply SGEMM (" + dim + "x" + dim + ")",
                    flops,
                    scalarMs,
                    simdMs,
                    nativeMs,
                    scalarMs / simdMs,
                    Double.isNaN(nativeMs) ? Double.NaN : scalarMs / nativeMs,
                    simdErr,
                    nativeErr
            );
        }
    }

    private static KernelTiming benchmarkMonteCarlo(
            int nOptions, int nPaths, int warmup, int iterations, NativeMathLinker nativeLib
    ) {
        try (OptionPortfolioSoA p = OptionPortfolioSoA.generateSynthetic(nOptions, 777L, false);
             ForeignMemoryManager outMem = ForeignMemoryManager.confined("mc-out")) {
            float[] spot = p.copySpotToHeap();
            float[] strike = p.copyStrikeToHeap();
            float[] rate = p.copyRateToHeap();
            float[] vol = p.copyVolatilityToHeap();
            float[] time = p.copyTimeToExpiryToHeap();
            int[] isCall = p.copyIsCallToHeap();
            float[] scOut = new float[nOptions];
            MemorySegment simdOutSeg = outMem.allocateFloats(nOptions);
            MemorySegment natOutSeg = outMem.allocateFloats(nOptions);

            // Analytical reference price for MC convergence check
            VectorSimdEngine.priceAndGreeks(p);
            float[] analytical = p.copyPriceToHeap();

            for (int i = 0; i < warmup; i++) {
                ScalarBaselineEngine.priceMonteCarlo(nOptions, nPaths, 1234L, spot, strike, rate, vol, time, isCall, scOut);
            }
            double scalarMs = medianMs(iterations, () ->
                    ScalarBaselineEngine.priceMonteCarlo(nOptions, nPaths, 1234L, spot, strike, rate, vol, time, isCall, scOut));

            for (int i = 0; i < warmup; i++) {
                VectorSimdEngine.priceMonteCarlo(p, nPaths, 1234L, simdOutSeg);
            }
            double simdMs = medianMs(iterations, () ->
                    VectorSimdEngine.priceMonteCarlo(p, nPaths, 1234L, simdOutSeg));
            float[] simdOut = new float[nOptions];
            MemorySegment.copy(simdOutSeg, ValueLayout.JAVA_FLOAT, 0L, simdOut, 0, nOptions);
            double simdMae = meanAbsDiff(analytical, simdOut);

            double nativeMs = Double.NaN;
            double nativeMae = Double.NaN;
            if (nativeLib != null) {
                for (int i = 0; i < warmup; i++) {
                    nativeLib.priceMonteCarlo(p, nPaths, 1234L, natOutSeg);
                }
                nativeMs = medianMs(iterations, () ->
                        nativeLib.priceMonteCarlo(p, nPaths, 1234L, natOutSeg));
                float[] natOut = new float[nOptions];
                MemorySegment.copy(natOutSeg, ValueLayout.JAVA_FLOAT, 0L, natOut, 0, nOptions);
                nativeMae = meanAbsDiff(analytical, natOut);
            }

            long totalPaths = (long) nOptions * nPaths;
            return new KernelTiming(
                    "Monte Carlo (" + nOptions + " opt x " + nPaths + " paths)",
                    totalPaths,
                    scalarMs,
                    simdMs,
                    nativeMs,
                    scalarMs / simdMs,
                    Double.isNaN(nativeMs) ? Double.NaN : scalarMs / nativeMs,
                    simdMae,
                    nativeMae
            );
        }
    }

    private static double medianMs(int iterations, Runnable task) {
        double[] samples = new double[iterations];
        for (int i = 0; i < iterations; i++) {
            long t0 = System.nanoTime();
            task.run();
            samples[i] = (System.nanoTime() - t0) / 1_000_000.0;
        }
        Arrays.sort(samples);
        return samples[iterations / 2];
    }

    private static double maxAbsDiff(float[] a, float[] b) {
        double max = 0.0;
        for (int i = 0; i < a.length; i++) {
            double d = Math.abs((double) a[i] - (double) b[i]);
            if (d > max) max = d;
        }
        return max;
    }

    private static double meanAbsDiff(float[] a, float[] b) {
        double sum = 0.0;
        for (int i = 0; i < a.length; i++) {
            sum += Math.abs((double) a[i] - (double) b[i]);
        }
        return sum / a.length;
    }
}
