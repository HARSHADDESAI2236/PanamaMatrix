package com.panamamatrix.memory;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Week 1 & Module 1: Foreign Memory Manager built on Project Panama (FFM API).
 *
 * Allocates strictly aligned, contiguous blocks of memory OUTSIDE the JVM heap
 * via {@link Arena} and {@link MemorySegment}, providing deterministic
 * deallocation with zero Garbage Collector involvement and strict bounds/lifetime
 * safety guaranteed by the JVM.
 */
public final class ForeignMemoryManager implements AutoCloseable {

    /** 32-byte alignment guarantees AVX2 256-bit (8-float) aligned loads/stores. */
    public static final long SIMD_ALIGNMENT_BYTES = 32L;

    /** 64-byte cache line alignment avoids false sharing between CPU cores. */
    public static final long CACHE_LINE_BYTES = 64L;

    private static final AtomicLong TOTAL_ALLOCATED_BYTES = new AtomicLong();
    private static final AtomicLong ACTIVE_BYTES = new AtomicLong();
    private static final AtomicLong TOTAL_FREED_BYTES = new AtomicLong();
    private static final AtomicLong ACTIVE_ARENAS = new AtomicLong();

    private final Arena arena;
    private final String label;
    private final AtomicLong localBytes = new AtomicLong();
    private volatile boolean closed;

    private ForeignMemoryManager(Arena arena, String label) {
        this.arena = Objects.requireNonNull(arena, "arena");
        this.label = label;
        ACTIVE_ARENAS.incrementAndGet();
    }

    /** Creates a confined (single-thread owned) off-heap arena with lowest overhead. */
    public static ForeignMemoryManager confined(String label) {
        return new ForeignMemoryManager(Arena.ofConfined(), label);
    }

    /** Creates a shared (multi-thread safe) off-heap arena for concurrent pipelines. */
    public static ForeignMemoryManager shared(String label) {
        return new ForeignMemoryManager(Arena.ofShared(), label);
    }

    public Arena arena() {
        ensureOpen();
        return arena;
    }

    public String label() {
        return label;
    }

    public boolean isClosed() {
        return closed;
    }

    public long allocatedBytes() {
        return localBytes.get();
    }

    /** Allocates a raw contiguous off-heap segment with the requested byte alignment. */
    public MemorySegment allocateBytes(long byteSize, long alignment) {
        ensureOpen();
        if (byteSize < 0) {
            throw new IllegalArgumentException("byteSize must be >= 0: " + byteSize);
        }
        if (alignment <= 0 || Long.bitCount(alignment) != 1) {
            throw new IllegalArgumentException("alignment must be a power of 2: " + alignment);
        }
        MemorySegment segment = arena.allocate(byteSize, alignment);
        localBytes.addAndGet(byteSize);
        TOTAL_ALLOCATED_BYTES.addAndGet(byteSize);
        ACTIVE_BYTES.addAndGet(byteSize);
        return segment;
    }

    /** Allocates a 32-byte AVX2-aligned contiguous array of float32 elements off-heap. */
    public MemorySegment allocateFloats(long count) {
        if (count < 0) {
            throw new IllegalArgumentException("count must be >= 0: " + count);
        }
        return allocateBytes(Math.multiplyExact(count, (long) Float.BYTES), SIMD_ALIGNMENT_BYTES);
    }

    /** Allocates a 32-byte AVX2-aligned contiguous array of int32 elements off-heap. */
    public MemorySegment allocateInts(long count) {
        if (count < 0) {
            throw new IllegalArgumentException("count must be >= 0: " + count);
        }
        return allocateBytes(Math.multiplyExact(count, (long) Integer.BYTES), SIMD_ALIGNMENT_BYTES);
    }

    /** Allocates a cache-line-aligned contiguous array of int64 elements off-heap. */
    public MemorySegment allocateLongs(long count) {
        if (count < 0) {
            throw new IllegalArgumentException("count must be >= 0: " + count);
        }
        return allocateBytes(Math.multiplyExact(count, (long) Long.BYTES), CACHE_LINE_BYTES);
    }

    /** Copies a Java float[] into a newly allocated off-heap AVX2-aligned segment. */
    public MemorySegment copyOf(float[] source) {
        MemorySegment segment = allocateFloats(source.length);
        MemorySegment.copy(source, 0, segment, ValueLayout.JAVA_FLOAT, 0L, source.length);
        return segment;
    }

    /** Copies a Java int[] into a newly allocated off-heap AVX2-aligned segment. */
    public MemorySegment copyOf(int[] source) {
        MemorySegment segment = allocateInts(source.length);
        MemorySegment.copy(source, 0, segment, ValueLayout.JAVA_INT, 0L, source.length);
        return segment;
    }

    /** Reads a float safely using a 64-bit element index (supports >2GB segments). */
    public static float getFloat(MemorySegment segment, long index) {
        return segment.get(ValueLayout.JAVA_FLOAT, index * Float.BYTES);
    }

    /** Writes a float safely using a 64-bit element index (supports >2GB segments). */
    public static void setFloat(MemorySegment segment, long index, float value) {
        segment.set(ValueLayout.JAVA_FLOAT, index * Float.BYTES, value);
    }

    /** Rounds an element count up to a multiple of 8 (AVX2 256-bit float vector width). */
    public static long roundUpToSimdWidth(long count) {
        return (count + 7L) & ~7L;
    }

    public static long globalTotalAllocatedBytes() {
        return TOTAL_ALLOCATED_BYTES.get();
    }

    public static long globalActiveBytes() {
        return ACTIVE_BYTES.get();
    }

    public static long globalTotalFreedBytes() {
        return TOTAL_FREED_BYTES.get();
    }

    public static long globalActiveArenas() {
        return ACTIVE_ARENAS.get();
    }

    private void ensureOpen() {
        if (closed || !arena.scope().isAlive()) {
            throw new IllegalStateException("ForeignMemoryManager '" + label + "' is already closed");
        }
    }

    @Override
    public void close() {
        if (!closed) {
            closed = true;
            long bytes = localBytes.getAndSet(0L);
            try {
                arena.close();
            } finally {
                ACTIVE_BYTES.addAndGet(-bytes);
                TOTAL_FREED_BYTES.addAndGet(bytes);
                ACTIVE_ARENAS.decrementAndGet();
            }
        }
    }

    @Override
    public String toString() {
        return "ForeignMemoryManager{label='" + label + "', allocatedMB="
                + (localBytes.get() / (1024.0 * 1024.0))
                + ", closed=" + closed + "}";
    }
}
