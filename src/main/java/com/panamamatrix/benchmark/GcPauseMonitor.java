package com.panamamatrix.benchmark;

import com.sun.management.GarbageCollectionNotificationInfo;

import javax.management.ListenerNotFoundException;
import javax.management.NotificationEmitter;
import javax.management.NotificationListener;
import javax.management.openmbean.CompositeData;
import java.lang.management.GarbageCollectorMXBean;
import java.lang.management.ManagementFactory;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Week 4: Generational ZGC pause-time monitor &amp; verifier.
 *
 * Subscribes to JVM GC notifications (including ZGC Pause vs Cycle events) to
 * verify sub-millisecond pause times for remaining on-heap objects.
 */
public final class GcPauseMonitor implements AutoCloseable {

    private final List<GarbageCollectorMXBean> gcBeans;
    private final List<NotificationEmitter> registeredEmitters = new ArrayList<>();
    private final NotificationListener listener;

    private final AtomicLong pauseCount = new AtomicLong();
    private final AtomicLong cycleCount = new AtomicLong();
    private final AtomicLong totalPauseMs = new AtomicLong();
    private final AtomicLong maxPauseMicros = new AtomicLong();
    private final List<String> gcNames = new CopyOnWriteArrayList<>();

    public record Snapshot(
            boolean usingZgc,
            boolean generationalHint,
            List<String> collectors,
            long pauseCount,
            long cycleCount,
            double maxPauseMs,
            long totalPauseMs
    ) {
        public boolean subMillisecondPauses() {
            return maxPauseMs < 1.0;
        }
    }

    public GcPauseMonitor() {
        this.gcBeans = ManagementFactory.getGarbageCollectorMXBeans();
        for (GarbageCollectorMXBean bean : gcBeans) {
            gcNames.add(bean.getName());
        }

        this.listener = (notification, handback) -> {
            if (!GarbageCollectionNotificationInfo.GARBAGE_COLLECTION_NOTIFICATION.equals(notification.getType())) {
                return;
            }
            GarbageCollectionNotificationInfo info =
                    GarbageCollectionNotificationInfo.from((CompositeData) notification.getUserData());
            String gcName = info.getGcName();
            long durationMs = info.getGcInfo().getDuration();

            if (gcName.contains("Cycles")) {
                cycleCount.incrementAndGet();
            } else {
                pauseCount.incrementAndGet();
                totalPauseMs.addAndGet(durationMs);
                long micros = durationMs * 1000L;
                maxPauseMicros.accumulateAndGet(micros, Math::max);
            }
        };

        for (GarbageCollectorMXBean bean : gcBeans) {
            if (bean instanceof NotificationEmitter emitter) {
                emitter.addNotificationListener(listener, null, null);
                registeredEmitters.add(emitter);
            }
        }
    }

    public static boolean isUsingZgc() {
        for (GarbageCollectorMXBean bean : ManagementFactory.getGarbageCollectorMXBeans()) {
            if (bean.getName().toLowerCase().contains("zgc")) {
                return true;
            }
        }
        return false;
    }

    public static boolean isGenerationalZgcActive() {
        boolean zgc = false;
        boolean minorMajor = false;
        for (GarbageCollectorMXBean bean : ManagementFactory.getGarbageCollectorMXBeans()) {
            String name = bean.getName().toLowerCase();
            if (name.contains("zgc")) {
                zgc = true;
                if (name.contains("minor") || name.contains("major")) {
                    minorMajor = true;
                }
            }
        }
        // In JDK 24+, ZGC is exclusively Generational (Minor/Major collectors).
        return zgc && (minorMajor || Runtime.version().feature() >= 24);
    }

    /** Generates controlled on-heap garbage to trigger and verify ZGC pause behavior. */
    public static long triggerOnHeapAllocationStress(int megabytes) {
        long sink = 0L;
        int chunkSize = 1024 * 64; // 64 KB byte[] chunks
        int chunks = Math.max(1, (megabytes * 1024) / 64);
        List<byte[]> ring = new ArrayList<>(64);
        for (int i = 0; i < chunks; i++) {
            byte[] buf = new byte[chunkSize];
            buf[0] = (byte) i;
            buf[chunkSize - 1] = (byte) (i ^ 0x5A);
            sink += buf[0] + buf[chunkSize - 1];
            if (ring.size() < 64) {
                ring.add(buf);
            } else {
                ring.set(i & 63, buf);
            }
        }
        return sink;
    }

    public Snapshot snapshot() {
        return new Snapshot(
                isUsingZgc(),
                isGenerationalZgcActive(),
                List.copyOf(gcNames),
                pauseCount.get(),
                cycleCount.get(),
                maxPauseMicros.get() / 1000.0,
                totalPauseMs.get()
        );
    }

    @Override
    public void close() {
        for (NotificationEmitter emitter : registeredEmitters) {
            try {
                emitter.removeNotificationListener(listener);
            } catch (ListenerNotFoundException ignored) {
                // ignore
            }
        }
        registeredEmitters.clear();
    }
}
