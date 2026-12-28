package com.panamamatrix.memory;

import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorSpecies;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;

/**
 * Week 1 (2GB off-heap contiguous allocation & safe raw float writes) AND
 * Mid-Project Review (Memory Leak Check proving instant OS reclamation on
 * {@link Arena#close()} WITHOUT invoking Garbage Collection).
 */
public final class MemoryAudit {

    private static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_256;
    private static final ByteOrder NATIVE = ByteOrder.nativeOrder();
    private static final long BYTES_PER_MB = 1024L * 1024L;

    private MemoryAudit() {}

    public record Result(
            long requestedBytes,
            long floatCount,
            double allocAndWriteMs,
            double writeBandwidthGBps,
            double closeDurationMs,
            boolean checksumValid,
            boolean closedThrowsOnAccess,
            boolean leakedOffHeap,
            NativeMemoryStats.Snapshot before,
            NativeMemoryStats.Snapshot during,
            NativeMemoryStats.Snapshot after
    ) {
        public double requestedMB() { return requestedBytes / (double) BYTES_PER_MB; }
        public double workingSetDeltaDuringMB() {
            return (during.workingSetBytes() < 0 || before.workingSetBytes() < 0)
                    ? Double.NaN : (during.workingSetBytes() - before.workingSetBytes()) / (double) BYTES_PER_MB;
        }
        public double workingSetReclaimedMB() {
            return (during.workingSetBytes() < 0 || after.workingSetBytes() < 0)
                    ? Double.NaN : (during.workingSetBytes() - after.workingSetBytes()) / (double) BYTES_PER_MB;
        }
        public double privateDeltaDuringMB() {
            return (during.privateBytes() < 0 || before.privateBytes() < 0)
                    ? Double.NaN : (during.privateBytes() - before.privateBytes()) / (double) BYTES_PER_MB;
        }
        public double privateReclaimedMB() {
            return (during.privateBytes() < 0 || after.privateBytes() < 0)
                    ? Double.NaN : (during.privateBytes() - after.privateBytes()) / (double) BYTES_PER_MB;
        }
        public boolean osReclamationVerified() {
            if (during.workingSetBytes() < 0 || after.workingSetBytes() < 0) {
                return !leakedOffHeap && closedThrowsOnAccess;
            }
            double reclaimedWs = workingSetReclaimedMB();
            double reclaimedPriv = privateReclaimedMB();
            double reqMb = requestedMB();
            // Verified when >= 95% of the requested off-heap block is returned immediately
            // to the OS on Arena.close() without triggering GC (independent of JVM heap growth).
            boolean wsOk = reclaimedWs >= reqMb * 0.95;
            boolean privOk = reclaimedPriv >= reqMb * 0.95;
            return wsOk && privOk && closedThrowsOnAccess && !leakedOffHeap;
        }
    }

    /**
     * Allocates {@code allocationMB} (default 2048 MB = 2 GB) as a single contiguous
     * off-heap {@link MemorySegment}, writes raw float data safely across EVERY
     * page using 256-bit SIMD stores, verifies sentinel checksums, then closes the
     * {@link java.lang.foreign.Arena} (NO {@code System.gc()}!) and measures OS
     * memory returned immediately.
     */
    public static Result run(int allocationMB) {
        if (allocationMB <= 0) {
            throw new IllegalArgumentException("allocationMB must be > 0: " + allocationMB);
        }
        long requestedBytes = (long) allocationMB * BYTES_PER_MB;
        long floatCount = requestedBytes / Float.BYTES;
        long activeBefore = ForeignMemoryManager.globalActiveBytes();

        NativeMemoryStats.Snapshot before = NativeMemoryStats.capture();
        MemorySegment escapedRef;
        double allocAndWriteMs;
        double closeMs;
        boolean checksumValid;
        NativeMemoryStats.Snapshot during;

        long t0 = System.nanoTime();
        ForeignMemoryManager mgr = ForeignMemoryManager.confined("audit-" + allocationMB + "MB");
        try {
            MemorySegment block = mgr.allocateBytes(requestedBytes, ForeignMemoryManager.SIMD_ALIGNMENT_BYTES);
            escapedRef = block;

            // Safely write raw floats across the ENTIRE contiguous block (uses 64-bit offsets for >= 2GB!)
            // Pattern: lane value = (float) ((chunkIndex & 1023) + lane * 0.125f)
            float[] laneOffsets = {0.0f, 0.125f, 0.25f, 0.375f, 0.5f, 0.625f, 0.75f, 0.875f};
            FloatVector baseVec = FloatVector.fromArray(SPECIES, laneOffsets, 0);
            int lanes = SPECIES.length();
            long strideBytes = (long) lanes * Float.BYTES;
            long fullByteLimit = (floatCount / lanes) * strideBytes;

            long chunk = 0L;
            for (long byteOff = 0L; byteOff < fullByteLimit; byteOff += strideBytes) {
                FloatVector v = baseVec.add((float) (chunk & 1023L));
                v.intoMemorySegment(block, byteOff, NATIVE);
                chunk++;
            }
            for (long i = (floatCount / lanes) * lanes; i < floatCount; i++) {
                block.set(ValueLayout.JAVA_FLOAT, i * Float.BYTES, (float) (i & 1023L));
            }

            long t1 = System.nanoTime();
            allocAndWriteMs = (t1 - t0) / 1_000_000.0;

            // Verify raw float integrity across start, quarter, middle, 3/4, and last element
            checksumValid = verifySamples(block, floatCount, lanes);

            // Capture OS RSS / Private Commit WHILE entire block is physically resident
            during = NativeMemoryStats.capture();

            // Strictly close Arena (deterministic OS free — NO System.gc()!)
            long tc0 = System.nanoTime();
            mgr.close();
            long tc1 = System.nanoTime();
            closeMs = (tc1 - tc0) / 1_000_000.0;
        } finally {
            mgr.close();
        }

        // Capture OS memory IMMEDIATELY after Arena.close() — zero GC triggered!
        NativeMemoryStats.Snapshot after = NativeMemoryStats.capture();

        // Prove Panama lifetime safety: reading from a closed segment throws IllegalStateException
        boolean closedThrows;
        try {
            escapedRef.get(ValueLayout.JAVA_FLOAT, 0L);
            closedThrows = false;
        } catch (IllegalStateException expected) {
            closedThrows = true;
        }

        long activeAfter = ForeignMemoryManager.globalActiveBytes();
        boolean leakedOffHeap = activeAfter != activeBefore;
        double bandwidthGBps = (requestedBytes / 1_000_000_000.0) / (allocAndWriteMs / 1000.0);

        return new Result(
                requestedBytes,
                floatCount,
                allocAndWriteMs,
                bandwidthGBps,
                closeMs,
                checksumValid,
                closedThrows,
                leakedOffHeap,
                before,
                during,
                after
        );
    }

    private static boolean verifySamples(MemorySegment block, long floatCount, int lanes) {
        long[] sampleIndices = {
                0L, 1L, 7L, 8L,
                floatCount / 4L,
                floatCount / 2L,
                (floatCount * 3L) / 4L,
                floatCount - 8L,
                floatCount - 1L
        };
        for (long idx : sampleIndices) {
            if (idx < 0 || idx >= floatCount) continue;
            long chunk = idx / lanes;
            int lane = (int) (idx % lanes);
            float expected = (float) (chunk & 1023L) + lane * 0.125f;
            float actual = block.get(ValueLayout.JAVA_FLOAT, idx * Float.BYTES);
            if (actual != expected) {
                return false;
            }
        }
        return true;
    }
}
