package com.panamamatrix.cli;

import com.panamamatrix.benchmark.BenchmarkSuite;
import com.panamamatrix.benchmark.GcPauseMonitor;
import com.panamamatrix.benchmark.PricingReport;
import com.panamamatrix.disruptor.MarketDataPipeline;
import com.panamamatrix.interop.NativeMathLinker;
import com.panamamatrix.memory.MemoryAudit;
import com.panamamatrix.memory.OptionPortfolioSoA;
import com.panamamatrix.simd.SimdAudit;
import com.panamamatrix.simd.VectorSimdEngine;

/**
 * Week 4 CLI Entry Point for PanamaMatrix.
 *
 * Usage:
 *   panamamatrix [command] [options]
 * Commands:
 *   all           Run full Week 1-4 benchmark, audits, streaming pipeline & ZGC report (default)
 *   memory-audit  Run Week 1 / Mid-Project 2GB off-heap allocation & OS reclamation proof
 *   simd-audit    Run Week 2 / Mid-Project SIMD-256 vs Scalar vs Native C benchmark
 *   greeks        Compute Delta, Gamma, Vega, Theta for 100k portfolio off-heap
 *   stream        Run Week 3 lock-free Ring Buffer market data ingestion pipeline
 *   gc-check      Run Week 4 Generational ZGC pause-time verification
 *   help          Show usage help
 */
public final class PanamaMatrixCli {

    private PanamaMatrixCli() {}

    public static void main(String[] args) {
        String command = "all";
        int portfolioSize = 100_000;
        int allocationMb = 2048;
        int mcOptions = 256;
        int mcPaths = 8192;
        int ticks = 200_000;
        int iterations = 25;
        int zgcStressMb = 256;
        boolean json = false;

        int idx = 0;
        if (args.length > 0 && !args[0].startsWith("-")) {
            command = args[0].toLowerCase();
            idx = 1;
        }

        for (int i = idx; i < args.length; i++) {
            String arg = args[i];
            switch (arg) {
                case "--portfolio" -> portfolioSize = parseIntArg(args, ++i, "--portfolio");
                case "--alloc-mb" -> allocationMb = parseIntArg(args, ++i, "--alloc-mb");
                case "--mc-options" -> mcOptions = parseIntArg(args, ++i, "--mc-options");
                case "--paths" -> mcPaths = parseIntArg(args, ++i, "--paths");
                case "--ticks" -> ticks = parseIntArg(args, ++i, "--ticks");
                case "--iterations" -> iterations = parseIntArg(args, ++i, "--iterations");
                case "--gc-stress-mb" -> zgcStressMb = parseIntArg(args, ++i, "--gc-stress-mb");
                case "--json" -> json = true;
                case "-h", "--help" -> command = "help";
                default -> {
                    System.err.println("Unknown option: " + arg);
                    printHelp();
                    System.exit(1);
                }
            }
        }

        BenchmarkSuite.Config cfg = new BenchmarkSuite.Config(
                portfolioSize, allocationMb, mcOptions, mcPaths, ticks, iterations, zgcStressMb, json);

        switch (command) {
            case "all" -> BenchmarkSuite.runAll(cfg);
            case "memory-audit" -> {
                try (NativeMathLinker nat = BenchmarkSuite.tryLoadNative()) {
                    System.out.println(PricingReport.formatEnvironmentHeader(
                            BenchmarkSuite.nativeInfo(nat),
                            VectorSimdEngine.engineBitWidth(),
                            VectorSimdEngine.preferredBitWidth()));
                    MemoryAudit.Result r = MemoryAudit.run(cfg.allocationMb());
                    System.out.print(PricingReport.formatMemoryAudit(r));
                    if (!r.osReclamationVerified()) {
                        System.exit(2);
                    }
                }
            }
            case "simd-audit" -> {
                try (NativeMathLinker nat = BenchmarkSuite.tryLoadNative()) {
                    System.out.println(PricingReport.formatEnvironmentHeader(
                            BenchmarkSuite.nativeInfo(nat),
                            VectorSimdEngine.engineBitWidth(),
                            VectorSimdEngine.preferredBitWidth()));
                    SimdAudit.AuditResult r = SimdAudit.run(
                            cfg.portfolioSize(), cfg.mcOptions(), cfg.mcPaths(), cfg.iterations(), nat);
                    System.out.print(PricingReport.formatSimdAudit(r));
                }
            }
            case "greeks" -> {
                try (OptionPortfolioSoA p = OptionPortfolioSoA.generateSynthetic(cfg.portfolioSize(), 2026L, false)) {
                    for (int w = 0; w < 10; w++) {
                        VectorSimdEngine.priceAndGreeks(p);
                    }
                    long t0 = System.nanoTime();
                    VectorSimdEngine.priceAndGreeks(p);
                    double ms = (System.nanoTime() - t0) / 1_000_000.0;
                    System.out.print(PricingReport.formatGreeksSummary(p.summarizeRisk(), ms, p.totalOffHeapBytes()));
                }
            }
            case "stream" -> {
                try (OptionPortfolioSoA p = OptionPortfolioSoA.generateSynthetic(cfg.portfolioSize(), 2026L, true)) {
                    MarketDataPipeline.StreamResult sr = MarketDataPipeline.run(p, cfg.ticks(), 4096);
                    System.out.print(PricingReport.formatMarketDataStream(sr));
                }
            }
            case "gc-check" -> {
                try (GcPauseMonitor gc = new GcPauseMonitor()) {
                    long sink = GcPauseMonitor.triggerOnHeapAllocationStress(cfg.zgcStressMb());
                    if (sink == Long.MIN_VALUE) System.out.println("unreachable");
                    System.out.print(PricingReport.formatGcReport(gc.snapshot(), cfg.zgcStressMb()));
                }
            }
            case "help" -> printHelp();
            default -> {
                System.err.println("Unknown command: " + command);
                printHelp();
                System.exit(1);
            }
        }
    }

    private static int parseIntArg(String[] args, int idx, String flag) {
        if (idx >= args.length) {
            System.err.println("Missing integer value for " + flag);
            System.exit(1);
        }
        return Integer.parseInt(args[idx]);
    }

    private static void printHelp() {
        System.out.println("""
                PanamaMatrix - Off-Heap Quantitative Pricing Engine (Java 25 + Project Panama + Vector API)

                Usage:
                  java --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED -XX:+UseZGC \\
                       -jar target/panama-matrix.jar [command] [options]

                Commands:
                  all             Run complete Week 1-4 suite and formatted latency/throughput report (default)
                  memory-audit    Allocate contiguous off-heap RAM (default 2048 MB) and verify OS reclamation
                  simd-audit      Compare Scalar Java vs FloatVector.SPECIES_256 vs Native C (Panama Linker)
                  greeks          Compute portfolio fair value & Greeks (Delta, Gamma, Vega, Theta) off-heap
                  stream          Run lock-free off-heap Ring Buffer market data ingestion pipeline
                  gc-check        Audit Generational ZGC pause times on remaining on-heap allocations
                  help            Display this help text

                Options:
                  --portfolio N   Number of derivatives in portfolio (default: 100000)
                  --alloc-mb N    Contiguous off-heap allocation size in MB (default: 2048)
                  --mc-options N  Options priced in Monte Carlo benchmark (default: 256)
                  --paths N       Monte Carlo paths per option (default: 8192)
                  --ticks N       Mock stock ticks streamed through Ring Buffer (default: 200000)
                  --iterations N  Measured benchmark iterations (default: 25)
                  --gc-stress-mb  On-heap stress allocation in MB for ZGC audit (default: 256)
                  --json          Output structured JSON report (for `all` command)
                """);
    }
}
