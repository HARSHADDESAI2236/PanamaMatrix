package com.panamamatrix.disruptor;

import com.panamamatrix.memory.ForeignMemoryManager;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.VarHandle;

/**
 * Week 3 &amp; Module 4: Low-Latency Lock-Free Disruptor-style SPSC Ring Buffer
 * backed entirely by an off-heap Project Panama {@link MemorySegment}.
 *
 * <ul>
 *   <li>Zero Java object allocation on publish or consume (ticks are packed 32-byte structs).</li>
 *   <li>Cache-line padded (128-byte spacing) producer &amp; consumer sequence counters to
 *       prevent false sharing across AMD/Intel spatial prefetchers.</li>
 *   <li>Lock-free acquire/release ordering via {@link VarHandle} (no synchronized/locks).</li>
 *   <li>Power-of-2 capacity with fast bitmask slot indexing.</li>
 * </ul>
 */
public final class OffHeapRingBuffer implements AutoCloseable {

    public static final int TICK_BYTES = 32;
    public static final long OFF_SYMBOL_ID = 0L;
    public static final long OFF_FLAGS = 4L;
    public static final long OFF_BID = 8L;
    public static final long OFF_ASK = 12L;
    public static final long OFF_LAST = 16L;
    public static final long OFF_VOLUME = 20L;
    public static final long OFF_TIMESTAMP_NS = 24L;

    // 128-byte padding eliminates false sharing between producer and consumer cores
    private static final long CONTROL_BYTES = 512L;
    private static final long OFF_PRODUCER_SEQ = 128L;
    private static final long OFF_CONSUMER_SEQ = 256L;
    private static final VarHandle LONG_VH = ValueLayout.JAVA_LONG.varHandle();

    private final ForeignMemoryManager memory;
    private final boolean ownsMemory;
    private final int capacity;
    private final long indexMask;
    private final MemorySegment buffer;
    private final MemorySegment control;

    // Local cached sequences (standard Disruptor optimization minimizing cross-core reads)
    private long producerSeqLocal = 0L;
    private long consumerSeqCache = 0L;
    private long consumerSeqLocal = 0L;
    private long producerSeqCache = 0L;

    private OffHeapRingBuffer(ForeignMemoryManager memory, boolean ownsMemory, int capacity) {
        if (capacity <= 0 || Integer.bitCount(capacity) != 1) {
            throw new IllegalArgumentException("Ring buffer capacity must be a power of 2: " + capacity);
        }
        this.memory = memory;
        this.ownsMemory = ownsMemory;
        this.capacity = capacity;
        this.indexMask = capacity - 1L;
        this.buffer = memory.allocateBytes((long) capacity * TICK_BYTES, ForeignMemoryManager.CACHE_LINE_BYTES);
        this.control = memory.allocateBytes(CONTROL_BYTES, ForeignMemoryManager.CACHE_LINE_BYTES);
        LONG_VH.setRelease(control, OFF_PRODUCER_SEQ, 0L);
        LONG_VH.setRelease(control, OFF_CONSUMER_SEQ, 0L);
    }

    public static OffHeapRingBuffer allocate(int capacity) {
        return new OffHeapRingBuffer(
                ForeignMemoryManager.shared("ring-buffer-" + capacity), true, capacity);
    }

    public static OffHeapRingBuffer allocateIn(ForeignMemoryManager memory, int capacity) {
        return new OffHeapRingBuffer(memory, false, capacity);
    }

    public int capacity() { return capacity; }
    public long totalOffHeapBytes() { return memory.allocatedBytes(); }

    public long producerSequence() {
        return (long) LONG_VH.getAcquire(control, OFF_PRODUCER_SEQ);
    }

    public long consumerSequence() {
        return (long) LONG_VH.getAcquire(control, OFF_CONSUMER_SEQ);
    }

    public long availableToRead() {
        return producerSequence() - consumerSequence();
    }

    /**
     * Zero-allocation lock-free publish directly into the off-heap MemorySegment slot.
     *
     * @return {@code true} if published, {@code false} if the ring buffer is full.
     */
    public boolean tryPublish(
            int symbolId, int flags, float bid, float ask, float last, float volume, long timestampNs
    ) {
        long seq = producerSeqLocal;
        long wrapPoint = seq - capacity;
        if (consumerSeqCache <= wrapPoint) {
            long currentConsumer = (long) LONG_VH.getAcquire(control, OFF_CONSUMER_SEQ);
            consumerSeqCache = currentConsumer;
            if (currentConsumer <= wrapPoint) {
                return false;
            }
        }
        long slotOff = (seq & indexMask) * TICK_BYTES;
        buffer.set(ValueLayout.JAVA_INT, slotOff + OFF_SYMBOL_ID, symbolId);
        buffer.set(ValueLayout.JAVA_INT, slotOff + OFF_FLAGS, flags);
        buffer.set(ValueLayout.JAVA_FLOAT, slotOff + OFF_BID, bid);
        buffer.set(ValueLayout.JAVA_FLOAT, slotOff + OFF_ASK, ask);
        buffer.set(ValueLayout.JAVA_FLOAT, slotOff + OFF_LAST, last);
        buffer.set(ValueLayout.JAVA_FLOAT, slotOff + OFF_VOLUME, volume);
        buffer.set(ValueLayout.JAVA_LONG, slotOff + OFF_TIMESTAMP_NS, timestampNs);

        long next = seq + 1L;
        producerSeqLocal = next;
        LONG_VH.setRelease(control, OFF_PRODUCER_SEQ, next);
        return true;
    }

    /**
     * Zero-allocation functional visitor invoked directly with the raw MemorySegment
     * and byte offset of each tick (no wrapper object created!).
     */
    @FunctionalInterface
    public interface TickVisitor {
        void onTick(MemorySegment ringBuffer, long slotByteOffset, long sequence);
    }

    /**
     * Drains up to {@code maxBatch} available ticks using acquire/release ordering.
     */
    public int drain(int maxBatch, TickVisitor visitor) {
        long cons = consumerSeqLocal;
        long avail = producerSeqCache - cons;
        if (avail < maxBatch) {
            long prod = (long) LONG_VH.getAcquire(control, OFF_PRODUCER_SEQ);
            producerSeqCache = prod;
            avail = prod - cons;
            if (avail <= 0L) {
                return 0;
            }
        }
        int toRead = (int) Math.min(avail, maxBatch);
        for (int i = 0; i < toRead; i++) {
            long seq = cons + i;
            long slotOff = (seq & indexMask) * TICK_BYTES;
            visitor.onTick(buffer, slotOff, seq);
        }
        long nextCons = cons + toRead;
        consumerSeqLocal = nextCons;
        LONG_VH.setRelease(control, OFF_CONSUMER_SEQ, nextCons);
        return toRead;
    }

    /** Helper getters operating directly on the slot byte offset with zero allocation. */
    public static int readSymbolId(MemorySegment buf, long slotOff) {
        return buf.get(ValueLayout.JAVA_INT, slotOff + OFF_SYMBOL_ID);
    }

    public static int readFlags(MemorySegment buf, long slotOff) {
        return buf.get(ValueLayout.JAVA_INT, slotOff + OFF_FLAGS);
    }

    public static float readBid(MemorySegment buf, long slotOff) {
        return buf.get(ValueLayout.JAVA_FLOAT, slotOff + OFF_BID);
    }

    public static float readAsk(MemorySegment buf, long slotOff) {
        return buf.get(ValueLayout.JAVA_FLOAT, slotOff + OFF_ASK);
    }

    public static float readLast(MemorySegment buf, long slotOff) {
        return buf.get(ValueLayout.JAVA_FLOAT, slotOff + OFF_LAST);
    }

    public static float readVolume(MemorySegment buf, long slotOff) {
        return buf.get(ValueLayout.JAVA_FLOAT, slotOff + OFF_VOLUME);
    }

    public static long readTimestampNs(MemorySegment buf, long slotOff) {
        return buf.get(ValueLayout.JAVA_LONG, slotOff + OFF_TIMESTAMP_NS);
    }

    @Override
    public void close() {
        if (ownsMemory) {
            memory.close();
        }
    }
}
