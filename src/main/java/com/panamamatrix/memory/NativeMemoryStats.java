package com.panamamatrix.memory;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;

/**
 * OS-level process memory probe implemented using Project Panama Linker itself
 * (no JNI, no external tools). Reads real kernel Working Set / RSS and Private
 * Commit bytes so the Mid-Project Review Memory Leak Check proves physical RAM
 * is returned immediately to the OS when an {@link Arena} closes.
 */
public final class NativeMemoryStats {

    private static final boolean IS_WINDOWS =
            System.getProperty("os.name", "").toLowerCase(Locale.ROOT).contains("win");

    // Windows PROCESS_MEMORY_COUNTERS_EX layout (x64): size = 80 bytes
    //   cb(0,4), PageFaultCount(4,4), PeakWorkingSetSize(8,8), WorkingSetSize(16,8),
    //   QuotaPeakPagedPoolUsage(24,8), QuotaPagedPoolUsage(32,8),
    //   QuotaPeakNonPagedPoolUsage(40,8), QuotaNonPagedPoolUsage(48,8),
    //   PagefileUsage(56,8), PeakPagefileUsage(64,8), PrivateUsage(72,8)
    private static final int PMC_EX_SIZE = 80;
    private static final long OFFSET_WORKING_SET = 16L;
    private static final long OFFSET_PEAK_WORKING_SET = 8L;
    private static final long OFFSET_PRIVATE_USAGE = 72L;

    private static final MethodHandle GET_CURRENT_PROCESS;
    private static final MethodHandle GET_PROCESS_MEMORY_INFO;
    private static final boolean WINDOWS_API_READY;

    static {
        MethodHandle gcp = null;
        MethodHandle gpmi = null;
        boolean ready = false;
        if (IS_WINDOWS) {
            try {
                Linker linker = Linker.nativeLinker();
                Arena global = Arena.global();
                SymbolLookup k32 = SymbolLookup.libraryLookup("kernel32.dll", global);
                gcp = linker.downcallHandle(
                        k32.find("GetCurrentProcess").orElseThrow(),
                        FunctionDescriptor.of(ValueLayout.ADDRESS));

                MemorySegment fnAddr = k32.find("K32GetProcessMemoryInfo")
                        .orElseGet(() -> SymbolLookup.libraryLookup("psapi.dll", global)
                                .find("GetProcessMemoryInfo").orElseThrow());
                gpmi = linker.downcallHandle(
                        fnAddr,
                        FunctionDescriptor.of(
                                ValueLayout.JAVA_INT,
                                ValueLayout.ADDRESS,
                                ValueLayout.ADDRESS,
                                ValueLayout.JAVA_INT));
                ready = true;
            } catch (Throwable ignored) {
                ready = false;
            }
        }
        GET_CURRENT_PROCESS = gcp;
        GET_PROCESS_MEMORY_INFO = gpmi;
        WINDOWS_API_READY = ready;
    }

    private NativeMemoryStats() {}

    public record Snapshot(
            long workingSetBytes,
            long privateBytes,
            long peakWorkingSetBytes,
            long jvmHeapUsedBytes,
            long jvmHeapCommittedBytes,
            String source
    ) {
        public double workingSetMB() { return workingSetBytes / (1024.0 * 1024.0); }
        public double privateMB() { return privateBytes / (1024.0 * 1024.0); }
        public double peakWorkingSetMB() { return peakWorkingSetBytes / (1024.0 * 1024.0); }
        public double jvmHeapUsedMB() { return jvmHeapUsedBytes / (1024.0 * 1024.0); }
        public double jvmHeapCommittedMB() { return jvmHeapCommittedBytes / (1024.0 * 1024.0); }
    }

    public static Snapshot capture() {
        Runtime rt = Runtime.getRuntime();
        long heapUsed = rt.totalMemory() - rt.freeMemory();
        long heapCommitted = rt.totalMemory();

        if (WINDOWS_API_READY) {
            try (Arena scratch = Arena.ofConfined()) {
                MemorySegment hProc = (MemorySegment) GET_CURRENT_PROCESS.invokeExact();
                MemorySegment counters = scratch.allocate(PMC_EX_SIZE, 8L);
                counters.set(ValueLayout.JAVA_INT, 0L, PMC_EX_SIZE);
                int ok = (int) GET_PROCESS_MEMORY_INFO.invokeExact(hProc, counters, PMC_EX_SIZE);
                if (ok != 0) {
                    long ws = counters.get(ValueLayout.JAVA_LONG, OFFSET_WORKING_SET);
                    long peak = counters.get(ValueLayout.JAVA_LONG, OFFSET_PEAK_WORKING_SET);
                    long priv = counters.get(ValueLayout.JAVA_LONG, OFFSET_PRIVATE_USAGE);
                    return new Snapshot(ws, priv, peak, heapUsed, heapCommitted, "Win32 K32GetProcessMemoryInfo (Panama)");
                }
            } catch (Throwable ignored) {
                // fall through
            }
        }

        // Linux /proc/self/statm fallback (page size assumed 4096 bytes)
        Path statm = Path.of("/proc/self/statm");
        if (Files.isReadable(statm)) {
            try {
                String[] parts = Files.readString(statm).trim().split("\\s+");
                if (parts.length >= 2) {
                    long pageSize = 4096L;
                    long virt = Long.parseLong(parts[0]) * pageSize;
                    long rss = Long.parseLong(parts[1]) * pageSize;
                    return new Snapshot(rss, virt, rss, heapUsed, heapCommitted, "/proc/self/statm");
                }
            } catch (Throwable ignored) {
                // fall through
            }
        }

        return new Snapshot(-1L, -1L, -1L, heapUsed, heapCommitted, "unavailable");
    }
}
