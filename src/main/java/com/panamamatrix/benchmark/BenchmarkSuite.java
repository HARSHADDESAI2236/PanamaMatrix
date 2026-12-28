package com.panamamatrix.benchmark;

import com.panamamatrix.disruptor.MarketDataPipeline;
import com.panamamatrix.interop.NativeMathLinker;
import com.panamamatrix.memory.MemoryAudit;
import com.panamamatrix.memory.OptionPortfolioSoA;
import com.panamamatrix.simd.SimdAudit;
import com.panamamatrix.simd.VectorSimdEngine;

import java.util.Locale;

/**
 * Orchestrates end-to-end execution across Weeks 1–4 deliverables.
 */
public final class BenchmarkSuite {

    private BenchmarkSuite() {}

    public record Config(
            int portfolioSize,
            int allocationMb,
            int mcOptions,
            int mcPaths,
            int ticks,
            int iterations,
            int zgcStressMb,
            boolean json
    ) {
        public static Config defaults() {
            return new Config(100_000, 2048, 256, 8192, 200_000, 25, 256, false);
        }
    }

    public static NativeMathLinker tryLoadNative() {
        try {
            return NativeMathLinker.loadDefault();
        } catch (UnsatisfiedLinkError e) {
            return null;
        }
    }

    public static String nativeInfo(NativeMathLinker nativeLib) {
        if (nativeLib == null) {
            return "NOT LOADED (run build.ps1 / build.sh to compile panama_math.dll)";
        }
        return nativeLib.libraryPath().toAbsolutePath() + " (ABI v" + nativeLib.version() + ", zero JNI)";
    }

    public static void runAll(Config cfg) {
        try (NativeMathLinker nativeLib = tryLoadNative();
             GcPauseMonitor gcMonitor = new GcPauseMonitor()) {

            if (cfg.json()) {
                runAllJson(cfg, nativeLib, gcMonitor);
                return;
            }

            System.out.println(PricingReport.formatEnvironmentHeader(
                    nativeInfo(nativeLib),
                    VectorSimdEngine.engineBitWidth(),
                    VectorSimdEngine.preferredBitWidth()));

            // Week 1 & Mid-Project Review: 2GB off-heap allocation + immediate OS reclamation check
            MemoryAudit.Result memResult = MemoryAudit.run(cfg.allocationMb());
            System.out.print(PricingReport.formatMemoryAudit(memResult));

            // Week 2 & Mid-Project Review: SIMD Audit (Scalar vs FloatVector.SPECIES_256 vs Native C)
            SimdAudit.AuditResult simdResult = SimdAudit.run(
                    cfg.portfolioSize(), cfg.mcOptions(), cfg.mcPaths(), cfg.iterations(), nativeLib);
            System.out.print(PricingReport.formatSimdAudit(simdResult));

            // Week 3: 100k portfolio Greeks + Lock-Free Off-Heap Ring Buffer pipeline
            try (OptionPortfolioSoA portfolio = OptionPortfolioSoA.generateSynthetic(cfg.portfolioSize(), 2026L, true)) {
                VectorSimdEngine.priceAndGreeks(portfolio); // warm
                long t0 = System.nanoTime();
                VectorSimdEngine.priceAndGreeks(portfolio);
                double computeMs = (System.nanoTime() - t0) / 1_000_000.0;
                OptionPortfolioSoA.PortfolioSummary summary = portfolio.summarizeRisk();
                System.out.print(PricingReport.formatGreeksSummary(summary, computeMs, portfolio.totalOffHeapBytes()));

                MarketDataPipeline.StreamResult streamResult =
                        MarketDataPipeline.run(portfolio, cfg.ticks(), 4096);
                System.out.print(PricingReport.formatMarketDataStream(streamResult));
            }

            // Week 4: Generational ZGC pause-time verification on remaining on-heap objects
            long sink = GcPauseMonitor.triggerOnHeapAllocationStress(cfg.zgcStressMb());
            if (sink == Long.MIN_VALUE) {
                System.out.println("unreachable");
            }
            System.out.print(PricingReport.formatGcReport(gcMonitor.snapshot(), cfg.zgcStressMb()));
            System.out.println("\n" + "=".repeat(86));
            System.out.println("  ALL 4-WEEK MILESTONES COMPLETE");
            System.out.println("=".repeat(86));
        }
    }

    private static void runAllJson(Config cfg, NativeMathLinker nativeLib, GcPauseMonitor gcMonitor) {
        MemoryAudit.Result mem = MemoryAudit.run(cfg.allocationMb());
        SimdAudit.AuditResult simd = SimdAudit.run(
                cfg.portfolioSize(), cfg.mcOptions(), cfg.mcPaths(), cfg.iterations(), nativeLib);
        MarketDataPipeline.StreamResult stream;
        double greeksMs;
        try (OptionPortfolioSoA p = OptionPortfolioSoA.generateSynthetic(cfg.portfolioSize(), 2026L, true)) {
            VectorSimdEngine.priceAndGreeks(p);
            long t0 = System.nanoTime();
            VectorSimdEngine.priceAndGreeks(p);
            greeksMs = (System.nanoTime() - t0) / 1_000_000.0;
            stream = MarketDataPipeline.run(p, cfg.ticks(), 4096);
        }
        GcPauseMonitor.triggerOnHeapAllocationStress(cfg.zgcStressMb());
        GcPauseMonitor.Snapshot gc = gcMonitor.snapshot();

        SimdAudit.KernelTiming bs = simd.blackScholesGreeks();
        System.out.printf(Locale.ROOT, """
                {
                  "jvm": "%s",
                  "vectorBits": %d,
                  "nativeLoaded": %s,
                  "memoryAudit": {
                    "requestedMB": %.1f,
                    "allocAndWriteMs": %.3f,
                    "writeGBps": %.2f,
                    "closeMs": %.3f,
                    "checksumValid": %s,
                    "closedThrowsOnAccess": %s,
                    "leakedOffHeap": %s,
                    "wsDeltaMB": %.1f,
                    "wsReclaimedMB": %.1f,
                    "privateDeltaMB": %.1f,
                    "privateReclaimedMB": %.1f
                  },
                  "blackScholesGreeks": {
                    "portfolioSize": %d,
                    "scalarMs": %.4f,
                    "simdMs": %.4f,
                    "nativeMs": %s,
                    "simdSpeedup": %.2f,
                    "nativeSpeedup": %s,
                    "maxAbsErrorSimd": %.6e
                  },
                  "greeksComputeMs": %.4f,
                  "stream": {
                    "ticks": %d,
                    "ticksPerSec": %.0f,
                    "p50Us": %.2f,
                    "p95Us": %.2f,
                    "p99Us": %.2f,
                    "maxUs": %.2f,
                    "consumerHeapBytes": %d
                  },
                  "gc": {
                    "zgcActive": %s,
                    "generational": %s,
                    "pauses": %d,
                    "cycles": %d,
                    "maxPauseMs": %.3f
                  }
                }
                """,
                System.getProperty("java.version"),
                simd.vectorBitWidth(),
                nativeLib != null,
                mem.requestedMB(), mem.allocAndWriteMs(), mem.writeBandwidthGBps(), mem.closeDurationMs(),
                mem.checksumValid(), mem.closedThrowsOnAccess(), mem.leakedOffHeap(),
                mem.workingSetDeltaDuringMB(), mem.workingSetReclaimedMB(),
                mem.privateDeltaDuringMB(), mem.privateReclaimedMB(),
                cfg.portfolioSize(), bs.scalarMs(), bs.simdMs(),
                Double.isNaN(bs.nativeMs()) ? "null" : String.format(Locale.ROOT, "%.4f", bs.nativeMs()),
                bs.simdVsScalarSpeedup(),
                Double.isNaN(bs.nativeVsScalarSpeedup()) ? "null" : String.format(Locale.ROOT, "%.2f", bs.nativeVsScalarSpeedup()),
                bs.maxAbsErrorSimd(),
                greeksMs,
                stream.ticksIngested(), stream.ticksPerSec(),
                stream.p50LatencyUs(), stream.p95LatencyUs(), stream.p99LatencyUs(), stream.maxLatencyUs(),
                stream.consumerHeapBytesAllocated(),
                gc.usingZgc(), gc.generationalHint(), gc.pauseCount(), gc.cycleCount(), gc.maxPauseMs()
        );
    }
}
