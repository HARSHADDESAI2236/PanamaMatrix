package com.panamamatrix;

import com.panamamatrix.benchmark.GcPauseMonitor;
import com.panamamatrix.disruptor.MarketDataPipeline;
import com.panamamatrix.disruptor.OffHeapRingBuffer;
import com.panamamatrix.interop.NativeMathLinker;
import com.panamamatrix.memory.ForeignMemoryManager;
import com.panamamatrix.memory.MemoryAudit;
import com.panamamatrix.memory.OptionPortfolioSoA;
import com.panamamatrix.simd.FastMathSimd;
import com.panamamatrix.simd.ScalarBaselineEngine;
import com.panamamatrix.simd.VectorSimdEngine;
import jdk.incubator.vector.FloatVector;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Self-contained verification suite covering all 4 weeks of PanamaMatrix:
 * memory safety, OS reclamation, mathematical accuracy, finite-difference Greeks,
 * Scalar vs SIMD-256 vs Native C parity, Monte Carlo convergence, lock-free ring
 * buffer ordering/wraparound, market data pipeline, and Generational ZGC check.
 */
public final class PanamaMatrixTests {

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) {
        System.out.println("=== PanamaMatrix Verification Suite ===");
        runTest("Off-heap alignment, bounds, and Arena close safety", PanamaMatrixTests::testOffHeapSafety);
        runTest("FastMathSimd accuracy (exp, log, normCdf, cosTwoPi)", PanamaMatrixTests::testFastMathAccuracy);
        runTest("Black-Scholes Hull textbook reference & Put-Call Parity", PanamaMatrixTests::testBlackScholesReferenceAndParity);
        runTest("Greeks verified against central finite differences", PanamaMatrixTests::testGreeksFiniteDifferences);
        runTest("Scalar vs SIMD-256 parity across 10,000 options", PanamaMatrixTests::testScalarVsSimdParity);
        runTest("Native C interop parity (Panama Linker, zero JNI)", PanamaMatrixTests::testNativeInteropParity);
        runTest("Monte Carlo convergence (Scalar, SIMD-256, Native C)", PanamaMatrixTests::testMonteCarloConvergence);
        runTest("OffHeapRingBuffer FIFO, wraparound, full/empty semantics", PanamaMatrixTests::testRingBuffer);
        runTest("MarketDataPipeline end-to-end ingestion & live repricing", PanamaMatrixTests::testMarketDataPipeline);
        runTest("MemoryAudit OS reclamation without GC (256 MB)", PanamaMatrixTests::testMemoryAuditReclamation);
        runTest("Generational ZGC detection & pause audit", PanamaMatrixTests::testZgcMonitor);

        System.out.printf("%nResults: %d passed, %d failed%n", passed, failed);
        if (failed > 0) {
            System.exit(1);
        }
    }

    private static void runTest(String name, Runnable test) {
        try {
            test.run();
            passed++;
            System.out.println("  [PASS] " + name);
        } catch (Throwable t) {
            failed++;
            System.out.println("  [FAIL] " + name + " -> " + t.getMessage());
            t.printStackTrace(System.out);
        }
    }

    private static void assertTrue(boolean cond, String msg) {
        if (!cond) throw new AssertionError(msg);
    }

    private static void assertClose(double expected, double actual, double tol, String msg) {
        double diff = Math.abs(expected - actual);
        if (Double.isNaN(diff) || diff > tol) {
            throw new AssertionError(String.format("%s: expected=%.6f actual=%.6f diff=%.6e tol=%.6e",
                    msg, expected, actual, diff, tol));
        }
    }

    private static void testOffHeapSafety() {
        long activeBefore = ForeignMemoryManager.globalActiveBytes();
        MemorySegment escaped;
        try (ForeignMemoryManager mem = ForeignMemoryManager.confined("test-safety")) {
            MemorySegment seg = mem.allocateFloats(1024);
            assertTrue((seg.address() & 31L) == 0L, "Segment must be 32-byte AVX2 aligned");
            ForeignMemoryManager.setFloat(seg, 0L, 123.5f);
            ForeignMemoryManager.setFloat(seg, 1023L, -42.25f);
            assertClose(123.5, ForeignMemoryManager.getFloat(seg, 0L), 1e-6, "first float");
            assertClose(-42.25, ForeignMemoryManager.getFloat(seg, 1023L), 1e-6, "last float");

            boolean oobThrew = false;
            try {
                ForeignMemoryManager.getFloat(seg, 1024L);
            } catch (IndexOutOfBoundsException expected) {
                oobThrew = true;
            }
            assertTrue(oobThrew, "Out-of-bounds read must throw IndexOutOfBoundsException");
            escaped = seg;
        }
        boolean closedThrew = false;
        try {
            ForeignMemoryManager.getFloat(escaped, 0L);
        } catch (IllegalStateException expected) {
            closedThrew = true;
        }
        assertTrue(closedThrew, "Use-after-close must throw IllegalStateException");
        assertTrue(ForeignMemoryManager.globalActiveBytes() == activeBefore, "Active bytes must return to baseline");
    }

    private static void testFastMathAccuracy() {
        float[] expInputs = {-20f, -5.5f, -1.0f, -0.001f, 0.0f, 0.5f, 1.0f, 5.5f};
        FloatVector expOut = FastMathSimd.exp(FloatVector.fromArray(FastMathSimd.F256, expInputs, 0));
        for (int i = 0; i < 8; i++) {
            double ref = Math.exp(expInputs[i]);
            double relErr = Math.abs(expOut.lane(i) - ref) / Math.max(1e-30, ref);
            assertTrue(relErr < 1e-5, "exp relErr too large at x=" + expInputs[i] + ": " + relErr);
        }

        float[] logInputs = {0.0001f, 0.05f, 0.5f, 0.99f, 1.0f, 1.5f, 10.0f, 500.0f};
        FloatVector logOut = FastMathSimd.log(FloatVector.fromArray(FastMathSimd.F256, logInputs, 0));
        for (int i = 0; i < 8; i++) {
            double ref = Math.log(logInputs[i]);
            assertClose(ref, logOut.lane(i), 1e-5, "log at x=" + logInputs[i]);
        }

        float[] cdfInputs = {-4.0f, -2.0f, -1.0f, -0.25f, 0.0f, 0.5f, 1.96f, 4.0f};
        FloatVector cdfOut = FastMathSimd.normCdf(FloatVector.fromArray(FastMathSimd.F256, cdfInputs, 0));
        for (int i = 0; i < 8; i++) {
            double ref = ScalarBaselineEngine.normCdf(cdfInputs[i]);
            assertClose(ref, cdfOut.lane(i), 2e-6, "normCdf at x=" + cdfInputs[i]);
        }

        float[] uInputs = {0.0f, 0.125f, 0.25f, 0.375f, 0.5f, 0.625f, 0.75f, 0.999f};
        FloatVector cosOut = FastMathSimd.cosTwoPi(FloatVector.fromArray(FastMathSimd.F256, uInputs, 0));
        for (int i = 0; i < 8; i++) {
            double ref = Math.cos(2.0 * Math.PI * uInputs[i]);
            assertClose(ref, cosOut.lane(i), 2e-6, "cosTwoPi at u=" + uInputs[i]);
        }
    }

    private static void testBlackScholesReferenceAndParity() {
        // Classic Hull textbook example: S=100, K=100, r=0.05, sigma=0.20, T=1.0
        try (OptionPortfolioSoA p = OptionPortfolioSoA.allocate(8)) {
            for (int i = 0; i < 8; i++) {
                long off = (long) i * Float.BYTES;
                p.spot().set(ValueLayout.JAVA_FLOAT, off, 100.0f);
                p.strike().set(ValueLayout.JAVA_FLOAT, off, 100.0f);
                p.rate().set(ValueLayout.JAVA_FLOAT, off, 0.05f);
                p.volatility().set(ValueLayout.JAVA_FLOAT, off, 0.20f);
                p.timeToExpiry().set(ValueLayout.JAVA_FLOAT, off, 1.0f);
                p.isCall().set(ValueLayout.JAVA_INT, off, (i & 1) == 0 ? 1 : 0);
            }
            VectorSimdEngine.priceAndGreeks(p);

            float callPrice = p.price().get(ValueLayout.JAVA_FLOAT, 0L);
            float putPrice = p.price().get(ValueLayout.JAVA_FLOAT, Float.BYTES);
            float callDelta = p.delta().get(ValueLayout.JAVA_FLOAT, 0L);
            float putDelta = p.delta().get(ValueLayout.JAVA_FLOAT, Float.BYTES);
            float gamma = p.gamma().get(ValueLayout.JAVA_FLOAT, 0L);
            float vega = p.vega().get(ValueLayout.JAVA_FLOAT, 0L);
            float callTheta = p.theta().get(ValueLayout.JAVA_FLOAT, 0L);
            float putTheta = p.theta().get(ValueLayout.JAVA_FLOAT, Float.BYTES);

            assertClose(10.45058, callPrice, 1e-3, "Hull call price");
            assertClose(5.57353, putPrice, 1e-3, "Hull put price");
            assertClose(100.0 - 100.0 * Math.exp(-0.05), callPrice - putPrice, 1e-3, "Put-Call Parity");
            assertClose(0.63683, callDelta, 1e-3, "Call delta");
            assertClose(-0.36317, putDelta, 1e-3, "Put delta");
            assertClose(0.018762, gamma, 1e-4, "Gamma");
            assertClose(37.5240, vega, 1e-2, "Vega (annualized)");
            assertClose(-6.4140, callTheta, 1e-2, "Call theta (annualized)");
            assertClose(-1.6579, putTheta, 1e-2, "Put theta (annualized)");
        }
    }

    private static void testGreeksFiniteDifferences() {
        float s = 142.5f, k = 150.0f, r = 0.042f, v = 0.28f, t = 0.75f;
        float hS = 0.05f, hV = 0.0005f, hT = 0.0005f;
        for (int isCall : new int[]{1, 0}) {
            double vMid = bsPriceScalar(s, k, r, v, t, isCall);
            double fdDelta = (bsPriceScalar(s + hS, k, r, v, t, isCall) - bsPriceScalar(s - hS, k, r, v, t, isCall)) / (2.0 * hS);
            double fdGamma = (bsPriceScalar(s + hS, k, r, v, t, isCall) - 2.0 * vMid + bsPriceScalar(s - hS, k, r, v, t, isCall)) / (hS * hS);
            double fdVega = (bsPriceScalar(s, k, r, v + hV, t, isCall) - bsPriceScalar(s, k, r, v - hV, t, isCall)) / (2.0 * hV);
            double fdTheta = -(bsPriceScalar(s, k, r, v, t + hT, isCall) - bsPriceScalar(s, k, r, v, t - hT, isCall)) / (2.0 * hT);

            try (OptionPortfolioSoA p = OptionPortfolioSoA.allocate(8)) {
                for (int i = 0; i < 8; i++) {
                    long off = (long) i * Float.BYTES;
                    p.spot().set(ValueLayout.JAVA_FLOAT, off, s);
                    p.strike().set(ValueLayout.JAVA_FLOAT, off, k);
                    p.rate().set(ValueLayout.JAVA_FLOAT, off, r);
                    p.volatility().set(ValueLayout.JAVA_FLOAT, off, v);
                    p.timeToExpiry().set(ValueLayout.JAVA_FLOAT, off, t);
                    p.isCall().set(ValueLayout.JAVA_INT, off, isCall);
                }
                VectorSimdEngine.priceAndGreeks(p);
                assertClose(fdDelta, p.delta().get(ValueLayout.JAVA_FLOAT, 0L), 1e-3, "FD Delta call=" + isCall);
                assertClose(fdGamma, p.gamma().get(ValueLayout.JAVA_FLOAT, 0L), 1e-3, "FD Gamma call=" + isCall);
                assertClose(fdVega, p.vega().get(ValueLayout.JAVA_FLOAT, 0L), 5e-2, "FD Vega call=" + isCall);
                assertClose(fdTheta, p.theta().get(ValueLayout.JAVA_FLOAT, 0L), 5e-2, "FD Theta call=" + isCall);
            }
        }
    }

    private static double bsPriceScalar(float s, float k, float r, float v, float t, int isCall) {
        float[] pr = new float[1], d = new float[1], g = new float[1], vg = new float[1], th = new float[1];
        ScalarBaselineEngine.priceAndGreeks(1,
                new float[]{s}, new float[]{k}, new float[]{r}, new float[]{v}, new float[]{t}, new int[]{isCall},
                pr, d, g, vg, th);
        return pr[0];
    }

    private static void testScalarVsSimdParity() {
        int n = 10_003; // intentionally not a multiple of 8 to test scalar tail!
        try (OptionPortfolioSoA p = OptionPortfolioSoA.generateSynthetic(n, 99L, false)) {
            float[] scP = new float[n], scD = new float[n], scG = new float[n], scV = new float[n], scT = new float[n];
            ScalarBaselineEngine.priceAndGreeks(n,
                    p.copySpotToHeap(), p.copyStrikeToHeap(), p.copyRateToHeap(),
                    p.copyVolatilityToHeap(), p.copyTimeToExpiryToHeap(), p.copyIsCallToHeap(),
                    scP, scD, scG, scV, scT);
            VectorSimdEngine.priceAndGreeks(p);

            float[] vecP = p.copyPriceToHeap(), vecD = p.copyDeltaToHeap(),
                    vecG = p.copyGammaToHeap(), vecV = p.copyVegaToHeap(), vecT = p.copyThetaToHeap();
            for (int i = 0; i < n; i++) {
                assertClose(scP[i], vecP[i], 5e-3, "Price parity i=" + i);
                assertClose(scD[i], vecD[i], 1e-4, "Delta parity i=" + i);
                assertClose(scG[i], vecG[i], 1e-4, "Gamma parity i=" + i);
                assertClose(scV[i], vecV[i], 5e-2, "Vega parity i=" + i);
                assertClose(scT[i], vecT[i], 5e-2, "Theta parity i=" + i);
            }
        }
    }

    private static void testNativeInteropParity() {
        try (NativeMathLinker nat = NativeMathLinker.loadDefault();
             OptionPortfolioSoA p = OptionPortfolioSoA.generateSynthetic(4099, 123L, false);
             ForeignMemoryManager mem = ForeignMemoryManager.confined("test-nat")) {
            assertTrue(nat.version() == 100, "Expected native ABI v100");

            // Black-Scholes + Greeks parity
            VectorSimdEngine.priceAndGreeks(p);
            float[] simdP = p.copyPriceToHeap(), simdD = p.copyDeltaToHeap();
            p.clearOutputs();
            nat.priceAndGreeks(p);
            float[] natP = p.copyPriceToHeap(), natD = p.copyDeltaToHeap();
            for (int i = 0; i < p.count(); i++) {
                assertClose(simdP[i], natP[i], 5e-3, "Native BS price i=" + i);
                assertClose(simdD[i], natD[i], 2e-4, "Native BS delta i=" + i);
            }

            // Element-wise mul & dot parity
            int n = 1027;
            MemorySegment a = mem.allocateFloats(n);
            MemorySegment b = mem.allocateFloats(n);
            MemorySegment o1 = mem.allocateFloats(n);
            MemorySegment o2 = mem.allocateFloats(n);
            double expectedDot = 0.0;
            for (int i = 0; i < n; i++) {
                float av = 1.0f + (i % 17) * 0.25f;
                float bv = 0.5f + (i % 13) * 0.125f;
                ForeignMemoryManager.setFloat(a, i, av);
                ForeignMemoryManager.setFloat(b, i, bv);
                expectedDot += (double) av * bv;
            }
            VectorSimdEngine.elementwiseMul(a, b, o1, n);
            nat.elementwiseMul(a, b, o2, n);
            for (int i = 0; i < n; i++) {
                assertClose(ForeignMemoryManager.getFloat(o1, i),
                        ForeignMemoryManager.getFloat(o2, i), 1e-5, "mul i=" + i);
            }
            assertClose(expectedDot, nat.dot(a, b, n), 1e-4, "pm_dot");

            // SGEMM parity (64x48 * 48x32)
            int m = 64, k = 48, cols = 32;
            MemorySegment ma = mem.allocateFloats(m * k);
            MemorySegment mb = mem.allocateFloats(k * cols);
            MemorySegment cSimd = mem.allocateFloats(m * cols);
            MemorySegment cNat = mem.allocateFloats(m * cols);
            for (int i = 0; i < m * k; i++) ForeignMemoryManager.setFloat(ma, i, (i % 11) * 0.1f - 0.5f);
            for (int i = 0; i < k * cols; i++) ForeignMemoryManager.setFloat(mb, i, (i % 7) * 0.2f - 0.6f);
            VectorSimdEngine.sgemm(m, cols, k, 1.25f, ma, mb, 0.0f, cSimd);
            nat.sgemm(m, cols, k, 1.25f, ma, mb, 0.0f, cNat);
            for (int i = 0; i < m * cols; i++) {
                assertClose(ForeignMemoryManager.getFloat(cSimd, i),
                        ForeignMemoryManager.getFloat(cNat, i), 1e-4, "sgemm i=" + i);
            }
        }
    }

    private static void testMonteCarloConvergence() {
        try (NativeMathLinker nat = NativeMathLinker.loadDefault();
             OptionPortfolioSoA p = OptionPortfolioSoA.allocate(8);
             ForeignMemoryManager mem = ForeignMemoryManager.confined("test-mc")) {
            for (int i = 0; i < 8; i++) {
                long off = (long) i * Float.BYTES;
                p.spot().set(ValueLayout.JAVA_FLOAT, off, 100.0f);
                p.strike().set(ValueLayout.JAVA_FLOAT, off, 100.0f);
                p.rate().set(ValueLayout.JAVA_FLOAT, off, 0.05f);
                p.volatility().set(ValueLayout.JAVA_FLOAT, off, 0.20f);
                p.timeToExpiry().set(ValueLayout.JAVA_FLOAT, off, 1.0f);
                p.isCall().set(ValueLayout.JAVA_INT, off, (i & 1) == 0 ? 1 : 0);
            }
            int paths = 65_536;
            float[] scOut = new float[8];
            ScalarBaselineEngine.priceMonteCarlo(8, paths, 42L,
                    p.copySpotToHeap(), p.copyStrikeToHeap(), p.copyRateToHeap(),
                    p.copyVolatilityToHeap(), p.copyTimeToExpiryToHeap(), p.copyIsCallToHeap(), scOut);

            MemorySegment simdOut = mem.allocateFloats(8);
            MemorySegment natOut = mem.allocateFloats(8);
            VectorSimdEngine.priceMonteCarlo(p, paths, 42L, simdOut);
            nat.priceMonteCarlo(p, paths, 42L, natOut);

            assertClose(10.4506, scOut[0], 0.20, "Scalar MC call");
            assertClose(5.5735, scOut[1], 0.20, "Scalar MC put");
            assertClose(10.4506, ForeignMemoryManager.getFloat(simdOut, 0), 0.20, "SIMD MC call");
            assertClose(5.5735, ForeignMemoryManager.getFloat(simdOut, 1), 0.20, "SIMD MC put");
            assertClose(10.4506, ForeignMemoryManager.getFloat(natOut, 0), 0.20, "Native MC call");
            assertClose(5.5735, ForeignMemoryManager.getFloat(natOut, 1), 0.20, "Native MC put");
        }
    }

    private static void testRingBuffer() {
        try (OffHeapRingBuffer rb = OffHeapRingBuffer.allocate(16)) {
            assertTrue(rb.availableToRead() == 0, "Initially empty");
            for (int i = 0; i < 16; i++) {
                assertTrue(rb.tryPublish(i, 1, 99f + i, 100f + i, 99.5f + i, 10f * i, 1000L + i),
                        "Publish should succeed for slot " + i);
            }
            assertTrue(!rb.tryPublish(99, 0, 0, 0, 0, 0, 0), "Full buffer must return false");

            // Drain half and push again to test wraparound
            AtomicInteger seen = new AtomicInteger();
            int d1 = rb.drain(8, (buf, off, seq) -> {
                int id = OffHeapRingBuffer.readSymbolId(buf, off);
                assertTrue(id == seen.get(), "FIFO order mismatch: expected " + seen.get() + " got " + id);
                assertClose(99.5 + id, OffHeapRingBuffer.readLast(buf, off), 1e-6, "last price");
                seen.incrementAndGet();
            });
            assertTrue(d1 == 8, "Expected 8 drained");

            for (int i = 16; i < 24; i++) {
                assertTrue(rb.tryPublish(i, 2, 100f + i, 101f + i, 100.5f + i, 1f, 2000L + i),
                        "Wraparound publish failed at " + i);
            }
            int d2 = rb.drain(32, (buf, off, seq) -> {
                int id = OffHeapRingBuffer.readSymbolId(buf, off);
                assertTrue(id == seen.get(), "Wraparound FIFO mismatch: expected " + seen.get() + " got " + id);
                seen.incrementAndGet();
            });
            assertTrue(d2 == 16 && seen.get() == 24, "Expected all 24 items drained");
        }
    }

    private static void testMarketDataPipeline() {
        try (OptionPortfolioSoA p = OptionPortfolioSoA.generateSynthetic(1024, 55L, true)) {
            MarketDataPipeline.StreamResult sr = MarketDataPipeline.run(p, 50_000, 256);
            assertTrue(sr.ticksIngested() == 50_000, "Expected 50k ingested ticks");
            assertTrue(sr.repricedOptions() > 0, "Expected live repricing updates");
            assertTrue(sr.ticksPerSec() > 10_000.0, "Throughput unexpectedly low: " + sr.ticksPerSec());
            assertTrue(Double.isFinite(sr.finalRisk().totalPrice()), "Final portfolio price must be finite");
            assertTrue(Double.isFinite(sr.finalRisk().netDelta()), "Final portfolio delta must be finite");
        }
    }

    private static void testMemoryAuditReclamation() {
        MemoryAudit.Result r = MemoryAudit.run(256);
        assertTrue(r.checksumValid(), "256 MB float checksum failed");
        assertTrue(r.closedThrowsOnAccess(), "Post-close access did not throw");
        assertTrue(!r.leakedOffHeap(), "Off-heap byte tracker reported leak");
        assertTrue(r.osReclamationVerified(), "OS memory reclamation failed: deltaWS="
                + r.workingSetDeltaDuringMB() + "MB reclaimedWS=" + r.workingSetReclaimedMB() + "MB");
    }

    private static void testZgcMonitor() {
        try (GcPauseMonitor monitor = new GcPauseMonitor()) {
            long sink = GcPauseMonitor.triggerOnHeapAllocationStress(64);
            assertTrue(sink != Long.MIN_VALUE, "stress sink check");
            GcPauseMonitor.Snapshot snap = monitor.snapshot();
            assertTrue(!snap.collectors().isEmpty(), "Expected GC MXBeans");
            if (snap.usingZgc()) {
                assertTrue(snap.generationalHint(), "JDK 25 ZGC must be generational");
            }
        }
    }
}
