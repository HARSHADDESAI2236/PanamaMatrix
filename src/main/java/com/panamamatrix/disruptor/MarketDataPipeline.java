package com.panamamatrix.disruptor;

import com.panamamatrix.memory.OptionPortfolioSoA;
import com.panamamatrix.simd.VectorSimdEngine;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.management.ManagementFactory;
import java.util.Arrays;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Week 3 — Real-time Market Data Ingestion &amp; Live Repricing Pipeline.
 *
 * A producer thread streams mock stock ticks directly into the off-heap lock-free
 * {@link OffHeapRingBuffer} (zero Tick objects created), while a consumer thread
 * drains ticks into the off-heap {@link OptionPortfolioSoA} spot vector in-place,
 * tracks microsecond wire-to-apply latency, and triggers SIMD Greeks recomputation.
 */
public final class MarketDataPipeline {

    private static final int RING_CAPACITY = 65_536; // 64K * 32B = 2 MB off-heap
    private static final int DRAIN_BATCH_SIZE = 256;

    private MarketDataPipeline() {}

    public record StreamResult(
            long ticksIngested,
            long repricedOptions,
            double totalDurationMs,
            double ticksPerSec,
            double p50LatencyUs,
            double p95LatencyUs,
            double p99LatencyUs,
            double maxLatencyUs,
            double meanLatencyUs,
            long producerBackpressureSpins,
            long consumerHeapBytesAllocated,
            long ringBufferOffHeapBytes,
            OptionPortfolioSoA.PortfolioSummary finalRisk
    ) {}

    public static StreamResult run(OptionPortfolioSoA portfolio, int totalTicks, int repriceBatchSize) {
        if (totalTicks <= 0) {
            throw new IllegalArgumentException("totalTicks must be > 0: " + totalTicks);
        }
        int portfolioCount = portfolio.count();
        int batchChunk = Math.max(8, Math.min(repriceBatchSize, portfolioCount));

        // Pre-allocate latency sample array (cap at 500k samples to keep memory tiny)
        int maxSamples = Math.min(totalTicks, 500_000);
        int sampleMaskStep = Math.max(1, totalTicks / maxSamples);
        long[] latencySamplesNs = new long[maxSamples];
        int[] sampleCount = {0};
        long[] latencySumNs = {0L};
        long[] latencyCount = {0L};
        long[] repriced = {0L};

        AtomicBoolean producerDone = new AtomicBoolean(false);
        AtomicLong backpressureSpins = new AtomicLong();
        AtomicLong consumerAllocBytes = new AtomicLong(-1L);
        AtomicLong[] dirtyCursor = {new AtomicLong(0L)};

        // Fully warm SIMD pricing kernels before measuring streaming latency & allocation
        for (int w = 0; w < 60; w++) {
            VectorSimdEngine.priceAndGreeks(portfolio);
        }

        try (OffHeapRingBuffer ring = OffHeapRingBuffer.allocate(RING_CAPACITY)) {
            long startNs = System.nanoTime();

            Thread producer = Thread.ofPlatform().name("pm-tick-producer").start(() -> {
                long x = 0x123456789ABCDEF1L;
                int sym = 0;
                long spins = 0L;
                MemorySegment strikeSeg = portfolio.strike();
                for (int i = 0; i < totalTicks; i++) {
                    // Fast inline xorshift64* (zero object allocation!)
                    x ^= x >>> 12;
                    x ^= x << 25;
                    x ^= x >>> 27;
                    long r = x * 0x2545F4914F6CDD1DL;
                    float pctMove = (((int) (r & 0xFFFF)) / 65535.0f - 0.5f) * 0.04f; // +/-2% around strike
                    // Read immutable strike segment to avoid cache-line contention with consumer writing spot
                    float baseSpot = strikeSeg.get(ValueLayout.JAVA_FLOAT, (long) sym * Float.BYTES);
                    float last = Math.max(1.0f, baseSpot * (1.0f + pctMove));
                    float spread = last * 0.0005f;
                    float bid = last - spread;
                    float ask = last + spread;
                    float volume = 100.0f + (int) ((r >>> 16) & 0x3FF);
                    long ts = System.nanoTime();

                    while (!ring.tryPublish(sym, 0, bid, ask, last, volume, ts)) {
                        spins++;
                        Thread.onSpinWait();
                    }

                    sym++;
                    if (sym >= portfolioCount) {
                        sym = 0;
                    }
                }
                backpressureSpins.set(spins);
                producerDone.set(true);
            });

            Thread consumer = Thread.ofPlatform().name("pm-greeks-consumer").start(() -> {
                long consumed = 0L;
                long pendingSinceReprice = 0L;
                int dirtyBase = 0;

                // Warm up visitor lambda before measuring allocation delta
                long allocStart = currentThreadAllocatedBytes();
                final long[] tickCounter = {0L};
                final OffHeapRingBuffer.TickVisitor visitor = (buf, slotOff, seq) -> {
                    long now = System.nanoTime();
                    int symbolId = OffHeapRingBuffer.readSymbolId(buf, slotOff);
                    float last = OffHeapRingBuffer.readLast(buf, slotOff);
                    long ts = OffHeapRingBuffer.readTimestampNs(buf, slotOff);

                    // Write tick spot price directly into off-heap SoA buffer (ZERO heap alloc!)
                    portfolio.spot().set(ValueLayout.JAVA_FLOAT, (long) symbolId * Float.BYTES, last);

                    long latNs = now - ts;
                    if (latNs >= 0L) {
                        latencySumNs[0] += latNs;
                        latencyCount[0]++;
                        long tc = tickCounter[0];
                        if ((tc % sampleMaskStep) == 0L && sampleCount[0] < latencySamplesNs.length) {
                            latencySamplesNs[sampleCount[0]++] = latNs;
                        }
                    }
                    tickCounter[0]++;
                };

                while (consumed < totalTicks) {
                    int n = ring.drain(DRAIN_BATCH_SIZE, visitor);
                    if (n == 0) {
                        if (producerDone.get() && ring.availableToRead() == 0) {
                            break;
                        }
                        Thread.onSpinWait();
                        continue;
                    }
                    consumed += n;
                    pendingSinceReprice += n;

                    // Trigger SIMD Greeks recalculation on live dirty slice (zero alloc!)
                    if (pendingSinceReprice >= batchChunk) {
                        int end = Math.min(dirtyBase + batchChunk, portfolioCount);
                        VectorSimdEngine.priceAndGreeksRange(portfolio, dirtyBase, end);
                        repriced[0] += (end - dirtyBase);
                        dirtyBase = (end >= portfolioCount) ? 0 : end;
                        pendingSinceReprice = 0L;
                    }
                }
                if (pendingSinceReprice > 0L) {
                    int end = Math.min(dirtyBase + batchChunk, portfolioCount);
                    VectorSimdEngine.priceAndGreeksRange(portfolio, dirtyBase, end);
                    repriced[0] += (end - dirtyBase);
                }

                long allocEnd = currentThreadAllocatedBytes();
                if (allocStart >= 0L && allocEnd >= 0L) {
                    consumerAllocBytes.set(allocEnd - allocStart);
                }
                dirtyCursor[0].set(consumed);
            });

            try {
                producer.join();
                consumer.join();
            } catch (InterruptedException ie) {
                Thread.currentThread().interrupt();
                throw new RuntimeException("MarketDataPipeline interrupted", ie);
            }

            double totalMs = (System.nanoTime() - startNs) / 1_000_000.0;
            long ingested = dirtyCursor[0].get();
            double ticksPerSec = ingested / (totalMs / 1000.0);

            int nSamples = sampleCount[0];
            Arrays.sort(latencySamplesNs, 0, nSamples);
            double p50Us = percentileUs(latencySamplesNs, nSamples, 0.50);
            double p95Us = percentileUs(latencySamplesNs, nSamples, 0.95);
            double p99Us = percentileUs(latencySamplesNs, nSamples, 0.99);
            double maxUs = nSamples > 0 ? latencySamplesNs[nSamples - 1] / 1000.0 : 0.0;
            double meanUs = latencyCount[0] > 0 ? (latencySumNs[0] / (double) latencyCount[0]) / 1000.0 : 0.0;

            return new StreamResult(
                    ingested,
                    repriced[0],
                    totalMs,
                    ticksPerSec,
                    p50Us,
                    p95Us,
                    p99Us,
                    maxUs,
                    meanUs,
                    backpressureSpins.get(),
                    consumerAllocBytes.get(),
                    ring.totalOffHeapBytes(),
                    portfolio.summarizeRisk()
            );
        }
    }

    private static double percentileUs(long[] sortedNs, int count, double p) {
        if (count == 0) return 0.0;
        int idx = Math.min(count - 1, (int) Math.ceil(p * count) - 1);
        return sortedNs[Math.max(0, idx)] / 1000.0;
    }

    private static long currentThreadAllocatedBytes() {
        try {
            var bean = ManagementFactory.getThreadMXBean();
            if (bean instanceof com.sun.management.ThreadMXBean sunBean) {
                return sunBean.getCurrentThreadAllocatedBytes();
            }
        } catch (Throwable ignored) {
            // Optional HotSpot MXBean
        }
        return -1L;
    }
}
