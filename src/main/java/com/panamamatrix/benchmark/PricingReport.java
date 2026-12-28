package com.panamamatrix.benchmark;

import com.panamamatrix.disruptor.MarketDataPipeline;
import com.panamamatrix.memory.MemoryAudit;
import com.panamamatrix.memory.OptionPortfolioSoA;
import com.panamamatrix.simd.SimdAudit;

import java.util.Locale;

/**
 * Week 4: Formats the complete PanamaMatrix latency, throughput, SIMD speedup,
 * OS memory reclamation, Greeks summary, and Generational ZGC report.
 */
public final class PricingReport {

    private static final String LINE = "=".repeat(86);
    private static final String THIN = "-".repeat(86);

    private PricingReport() {}

    public static String formatEnvironmentHeader(String nativeLibInfo, int vectorBits, int preferredBits) {
        StringBuilder sb = new StringBuilder();
        sb.append(LINE).append('\n');
        sb.append("  PANAMAMATRIX :: Off-Heap Quantitative Pricing Engine (Java 25 + Panama + AVX2)\n");
        sb.append(LINE).append('\n');
        sb.append(String.format(Locale.ROOT, "  JVM Runtime       : %s (%s)%n",
                System.getProperty("java.version"), System.getProperty("java.vm.name")));
        sb.append(String.format(Locale.ROOT, "  OS / Arch / Cores : %s %s / %s / %d logical CPUs%n",
                System.getProperty("os.name"), System.getProperty("os.version"),
                System.getProperty("os.arch"), Runtime.getRuntime().availableProcessors()));
        sb.append(String.format(Locale.ROOT, "  Vector Engine     : FloatVector.SPECIES_256 (%d-bit; CPU preferred %d-bit)%n",
                vectorBits, preferredBits));
        sb.append(String.format(Locale.ROOT, "  Native C Library  : %s%n", nativeLibInfo));
        sb.append(String.format(Locale.ROOT, "  Garbage Collector : %s%n",
                GcPauseMonitor.isGenerationalZgcActive() ? "Generational ZGC (active)"
                        : (GcPauseMonitor.isUsingZgc() ? "ZGC (active)" : "Non-ZGC (pass -XX:+UseZGC)")));
        sb.append(LINE);
        return sb.toString();
    }

    public static String formatMemoryAudit(MemoryAudit.Result r) {
        StringBuilder sb = new StringBuilder();
        sb.append("\n[WEEK 1 & MID-PROJECT REVIEW] Off-Heap Allocation & Memory Leak Check\n");
        sb.append(THIN).append('\n');
        sb.append(String.format(Locale.ROOT, "  Contiguous Block  : %.1f MB (%,d bytes, %,d float32 values)%n",
                r.requestedMB(), r.requestedBytes(), r.floatCount()));
        sb.append(String.format(Locale.ROOT, "  Alloc + SIMD Fill : %.2f ms  (%.2f GB/s write bandwidth)%n",
                r.allocAndWriteMs(), r.writeBandwidthGBps()));
        sb.append(String.format(Locale.ROOT, "  Arena.close()     : %.3f ms  (NO System.gc() invoked)%n",
                r.closeDurationMs()));
        sb.append(String.format(Locale.ROOT, "  Telemetry Source  : %s%n", r.before().source()));
        if (r.before().workingSetBytes() >= 0) {
            sb.append(String.format(Locale.ROOT, "  OS Working Set    : before %.1f MB -> during %.1f MB (+%.1f MB) -> after %.1f MB (-%.1f MB)%n",
                    r.before().workingSetMB(), r.during().workingSetMB(), r.workingSetDeltaDuringMB(),
                    r.after().workingSetMB(), r.workingSetReclaimedMB()));
            sb.append(String.format(Locale.ROOT, "  OS Private Commit : before %.1f MB -> during %.1f MB (+%.1f MB) -> after %.1f MB (-%.1f MB)%n",
                    r.before().privateMB(), r.during().privateMB(), r.privateDeltaDuringMB(),
                    r.after().privateMB(), r.privateReclaimedMB()));
        }
        sb.append(String.format(Locale.ROOT, "  JVM Heap Used     : before %.1f MB -> during %.1f MB -> after %.1f MB%n",
                r.before().jvmHeapUsedMB(), r.during().jvmHeapUsedMB(), r.after().jvmHeapUsedMB()));
        sb.append(String.format(Locale.ROOT, "  Float Checksum    : %s | Post-close Safety Throw: %s | Leaked Off-Heap: %s%n",
                passFail(r.checksumValid()), passFail(r.closedThrowsOnAccess()),
                r.leakedOffHeap() ? "YES [FAIL]" : "0 B [PASS]"));
        sb.append(String.format(Locale.ROOT, "  OS Reclamation    : %s%n",
                r.osReclamationVerified() ? "VERIFIED [PASS]" : "UNVERIFIED [CHECK]"));
        return sb.toString();
    }

    public static String formatSimdAudit(SimdAudit.AuditResult audit) {
        StringBuilder sb = new StringBuilder();
        sb.append("\n[WEEK 2 & MID-PROJECT REVIEW] SIMD Audit: Scalar Java vs AVX2 Vector API vs Native C\n");
        sb.append(THIN).append('\n');
        sb.append(String.format(Locale.ROOT, "  %-38s %9s %9s %9s %8s %8s%n",
                "Kernel (median)", "Scalar", "SIMD-256", "Native-C", "SIMD x", "Nat x"));
        sb.append(String.format(Locale.ROOT, "  %-38s %9s %9s %9s %8s %8s%n",
                "--------------------------------------", "---------", "---------", "---------", "--------", "--------"));
        appendKernelRow(sb, audit.blackScholesGreeks());
        appendKernelRow(sb, audit.elementwiseMul());
        appendKernelRow(sb, audit.matrixSgemm());
        appendKernelRow(sb, audit.monteCarlo());

        SimdAudit.KernelTiming bs = audit.blackScholesGreeks();
        sb.append(String.format(Locale.ROOT, "%n  BS+Greeks Throughput : Scalar %.2fM opt/s | SIMD-256 %.2fM opt/s | Native C %s%n",
                bs.scalarThroughputPerSec() / 1e6,
                bs.simdThroughputPerSec() / 1e6,
                Double.isNaN(bs.nativeThroughputPerSec()) ? "N/A"
                        : String.format(Locale.ROOT, "%.2fM opt/s", bs.nativeThroughputPerSec() / 1e6)));
        sb.append(String.format(Locale.ROOT, "  SGEMM Throughput     : Scalar %.2f GFLOPS | SIMD-256 %.2f GFLOPS | Native C %s%n",
                audit.matrixSgemm().scalarThroughputPerSec() / 1e9,
                audit.matrixSgemm().simdThroughputPerSec() / 1e9,
                Double.isNaN(audit.matrixSgemm().nativeThroughputPerSec()) ? "N/A"
                        : String.format(Locale.ROOT, "%.2f GFLOPS", audit.matrixSgemm().nativeThroughputPerSec() / 1e9)));
        sb.append(String.format(Locale.ROOT, "  Numerical Max Err    : BS+Greeks SIMD=%.2e, Native=%.2e | MC Mean Err SIMD=%.3f, Native=%s%n",
                bs.maxAbsErrorSimd(), bs.maxAbsErrorNative(),
                audit.monteCarlo().maxAbsErrorSimd(),
                Double.isNaN(audit.monteCarlo().maxAbsErrorNative()) ? "N/A"
                        : String.format(Locale.ROOT, "%.3f", audit.monteCarlo().maxAbsErrorNative())));
        sb.append(String.format(Locale.ROOT, "  Target Speedup (4-8x): %.2fx on Black-Scholes + Greeks [%s]%n",
                bs.simdVsScalarSpeedup(),
                audit.meetsSpeedupTarget(4.0) ? "PASS" : "BELOW TARGET"));
        return sb.toString();
    }

    private static void appendKernelRow(StringBuilder sb, SimdAudit.KernelTiming k) {
        String natMs = Double.isNaN(k.nativeMs()) ? "N/A" : String.format(Locale.ROOT, "%7.3fms", k.nativeMs());
        String natSp = Double.isNaN(k.nativeVsScalarSpeedup()) ? "N/A" : String.format(Locale.ROOT, "%6.2fx", k.nativeVsScalarSpeedup());
        sb.append(String.format(Locale.ROOT, "  %-38s %7.3fms %7.3fms %9s %7.2fx %8s%n",
                k.name(), k.scalarMs(), k.simdMs(), natMs, k.simdVsScalarSpeedup(), natSp));
    }

    public static String formatGreeksSummary(OptionPortfolioSoA.PortfolioSummary s, double computeMs, long offHeapBytes) {
        StringBuilder sb = new StringBuilder();
        sb.append("\n[WEEK 3] Portfolio Risk & Greeks Summary (Off-Heap SIMD-256)\n");
        sb.append(THIN).append('\n');
        sb.append(String.format(Locale.ROOT, "  Portfolio Size    : %,d derivatives (%.2f MB off-heap SoA, 32-byte aligned)%n",
                s.count(), offHeapBytes / (1024.0 * 1024.0)));
        sb.append(String.format(Locale.ROOT, "  Reprice Latency   : %.3f ms  (%,.0f options/sec)%n",
                computeMs, s.count() / (computeMs / 1000.0)));
        sb.append(String.format(Locale.ROOT, "  Total Fair Value  : $%,.2f%n", s.totalPrice()));
        sb.append(String.format(Locale.ROOT, "  Net Delta (dV/dS) : %,.2f%n", s.netDelta()));
        sb.append(String.format(Locale.ROOT, "  Total Gamma       : %,.4f%n", s.totalGamma()));
        sb.append(String.format(Locale.ROOT, "  Total Vega (1%%)   : $%,.2f  (annualized: $%,.2f)%n",
                s.totalVegaPer1Pct(), s.totalVega()));
        sb.append(String.format(Locale.ROOT, "  Total Theta (/day): $%,.2f  (annualized: $%,.2f)%n",
                s.totalThetaPerDay(), s.totalThetaAnnual()));
        return sb.toString();
    }

    public static String formatMarketDataStream(MarketDataPipeline.StreamResult s) {
        StringBuilder sb = new StringBuilder();
        sb.append("\n[WEEK 3] Lock-Free Off-Heap Ring Buffer Market Data Pipeline\n");
        sb.append(THIN).append('\n');
        sb.append(String.format(Locale.ROOT, "  Ring Buffer Size  : %.2f MB off-heap (65,536 x 32-byte padded slots)%n",
                s.ringBufferOffHeapBytes() / (1024.0 * 1024.0)));
        sb.append(String.format(Locale.ROOT, "  Ticks Ingested    : %,d in %.2f ms  (%,.0f ticks/sec)%n",
                s.ticksIngested(), s.totalDurationMs(), s.ticksPerSec()));
        sb.append(String.format(Locale.ROOT, "  Options Repriced  : %,d live Greeks updates%n", s.repricedOptions()));
        sb.append(String.format(Locale.ROOT, "  Tick-to-Apply Lat : mean %.2f us | p50 %.2f us | p95 %.2f us | p99 %.2f us | max %.2f us%n",
                s.meanLatencyUs(), s.p50LatencyUs(), s.p95LatencyUs(), s.p99LatencyUs(), s.maxLatencyUs()));
        sb.append(String.format(Locale.ROOT, "  Consumer Heap All : %s | Producer Spin Waits: %,d%n",
                s.consumerHeapBytesAllocated() < 0 ? "unavailable"
                        : String.format(Locale.ROOT, "%,d bytes", s.consumerHeapBytesAllocated()),
                s.producerBackpressureSpins()));
        return sb.toString();
    }

    public static String formatGcReport(GcPauseMonitor.Snapshot gc, int stressMb) {
        StringBuilder sb = new StringBuilder();
        sb.append("\n[WEEK 4] Generational ZGC Pause-Time Audit\n");
        sb.append(THIN).append('\n');
        sb.append(String.format(Locale.ROOT, "  Collectors        : %s%n", String.join(", ", gc.collectors())));
        sb.append(String.format(Locale.ROOT, "  On-Heap Stress    : %d MB allocated during audit%n", stressMb));
        sb.append(String.format(Locale.ROOT, "  ZGC Active        : %s | Generational Mode: %s%n",
                passFail(gc.usingZgc()), passFail(gc.generationalHint())));
        sb.append(String.format(Locale.ROOT, "  GC Pauses / Cycles: %d pauses / %d cycles | Total Pause: %d ms | Max Pause: %.3f ms [%s]%n",
                gc.pauseCount(), gc.cycleCount(), gc.totalPauseMs(), gc.maxPauseMs(),
                gc.subMillisecondPauses() ? "SUB-MS PASS" : "CHECK"));
        return sb.toString();
    }

    private static String passFail(boolean ok) {
        return ok ? "YES [PASS]" : "NO [FAIL]";
    }
}
