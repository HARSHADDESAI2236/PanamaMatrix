package com.panamamatrix.interop;

import com.panamamatrix.memory.OptionPortfolioSoA;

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
 * Week 2 &amp; Module 3: Native C-Interop via Project Panama {@link Linker} and
 * {@link SymbolLookup} — ZERO JNI wrapper code!
 *
 * Dynamically binds to {@code native/panama_math.dll} (Windows) or
 * {@code native/libpanama_math.so} (Linux) / {@code .dylib} (macOS) and passes
 * off-heap {@link MemorySegment} base pointers directly into native C kernels.
 */
public final class NativeMathLinker implements AutoCloseable {

    private final Arena libraryArena;
    private final Path libraryPath;
    private final int version;

    private final MethodHandle pmElementwiseMul;
    private final MethodHandle pmDot;
    private final MethodHandle pmSgemm;
    private final MethodHandle pmBlackScholesGreeksBatch;
    private final MethodHandle pmMonteCarloBatch;

    private NativeMathLinker(Arena arena, Path path) {
        this.libraryArena = arena;
        this.libraryPath = path;

        Linker linker = Linker.nativeLinker();
        SymbolLookup lookup = SymbolLookup.libraryLookup(path.toAbsolutePath(), arena);

        MethodHandle pmVersion = linker.downcallHandle(
                lookup.find("pm_version").orElseThrow(() -> new UnsatisfiedLinkError("Missing pm_version")),
                FunctionDescriptor.of(ValueLayout.JAVA_INT));
        try {
            this.version = (int) pmVersion.invokeExact();
        } catch (Throwable t) {
            throw new RuntimeException("Failed invoking pm_version in " + path, t);
        }

        this.pmElementwiseMul = linker.downcallHandle(
                lookup.find("pm_elementwise_mul").orElseThrow(),
                FunctionDescriptor.ofVoid(
                        ValueLayout.ADDRESS, // const float* a
                        ValueLayout.ADDRESS, // const float* b
                        ValueLayout.ADDRESS, // float* out
                        ValueLayout.JAVA_LONG // int64_t n
                ));

        this.pmDot = linker.downcallHandle(
                lookup.find("pm_dot").orElseThrow(),
                FunctionDescriptor.of(
                        ValueLayout.JAVA_DOUBLE,
                        ValueLayout.ADDRESS, // const float* a
                        ValueLayout.ADDRESS, // const float* b
                        ValueLayout.JAVA_LONG // int64_t n
                ));

        this.pmSgemm = linker.downcallHandle(
                lookup.find("pm_sgemm").orElseThrow(),
                FunctionDescriptor.ofVoid(
                        ValueLayout.JAVA_INT,   // m
                        ValueLayout.JAVA_INT,   // n
                        ValueLayout.JAVA_INT,   // k
                        ValueLayout.JAVA_FLOAT, // alpha
                        ValueLayout.ADDRESS,    // a
                        ValueLayout.ADDRESS,    // b
                        ValueLayout.JAVA_FLOAT, // beta
                        ValueLayout.ADDRESS     // c
                ));

        this.pmBlackScholesGreeksBatch = linker.downcallHandle(
                lookup.find("pm_black_scholes_greeks_batch").orElseThrow(),
                FunctionDescriptor.ofVoid(
                        ValueLayout.JAVA_LONG, // n
                        ValueLayout.ADDRESS,   // spot
                        ValueLayout.ADDRESS,   // strike
                        ValueLayout.ADDRESS,   // rate
                        ValueLayout.ADDRESS,   // vol
                        ValueLayout.ADDRESS,   // time_to_expiry
                        ValueLayout.ADDRESS,   // is_call
                        ValueLayout.ADDRESS,   // out_price
                        ValueLayout.ADDRESS,   // out_delta
                        ValueLayout.ADDRESS,   // out_gamma
                        ValueLayout.ADDRESS,   // out_vega
                        ValueLayout.ADDRESS    // out_theta
                ));

        this.pmMonteCarloBatch = linker.downcallHandle(
                lookup.find("pm_monte_carlo_batch").orElseThrow(),
                FunctionDescriptor.ofVoid(
                        ValueLayout.JAVA_LONG, // n_options
                        ValueLayout.JAVA_INT,  // n_paths
                        ValueLayout.JAVA_LONG, // seed
                        ValueLayout.ADDRESS,   // spot
                        ValueLayout.ADDRESS,   // strike
                        ValueLayout.ADDRESS,   // rate
                        ValueLayout.ADDRESS,   // vol
                        ValueLayout.ADDRESS,   // time_to_expiry
                        ValueLayout.ADDRESS,   // is_call
                        ValueLayout.ADDRESS    // out_price
                ));
    }

    /** Discovers and loads the native library from standard project paths. */
    public static NativeMathLinker loadDefault() {
        String libName = defaultLibraryFileName();
        String explicit = System.getProperty("panamamatrix.native.lib");
        if (explicit != null && !explicit.isBlank()) {
            Path p = Path.of(explicit);
            if (Files.exists(p)) {
                return load(p);
            }
        }
        Path[] candidates = {
                Path.of("native", libName),
                Path.of("target", libName),
                Path.of(libName),
                Path.of("..", "native", libName)
        };
        for (Path candidate : candidates) {
            if (Files.exists(candidate)) {
                return load(candidate);
            }
        }
        throw new UnsatisfiedLinkError("Native library '" + libName
                + "' not found. Run build.ps1 (Windows) or build.sh (Linux/macOS) first.");
    }

    public static NativeMathLinker load(Path libraryPath) {
        return new NativeMathLinker(Arena.ofShared(), libraryPath);
    }

    public static String defaultLibraryFileName() {
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        if (os.contains("win")) return "panama_math.dll";
        if (os.contains("mac")) return "libpanama_math.dylib";
        return "libpanama_math.so";
    }

    public Path libraryPath() { return libraryPath; }
    public int version() { return version; }

    public void elementwiseMul(MemorySegment a, MemorySegment b, MemorySegment out, long n) {
        try {
            pmElementwiseMul.invokeExact(a, b, out, n);
        } catch (Throwable t) {
            throw new RuntimeException("pm_elementwise_mul failed", t);
        }
    }

    public double dot(MemorySegment a, MemorySegment b, long n) {
        try {
            return (double) pmDot.invokeExact(a, b, n);
        } catch (Throwable t) {
            throw new RuntimeException("pm_dot failed", t);
        }
    }

    public void sgemm(int m, int n, int k, float alpha, MemorySegment a, MemorySegment b, float beta, MemorySegment c) {
        try {
            pmSgemm.invokeExact(m, n, k, alpha, a, b, beta, c);
        } catch (Throwable t) {
            throw new RuntimeException("pm_sgemm failed", t);
        }
    }

    public void priceAndGreeks(OptionPortfolioSoA p) {
        try {
            pmBlackScholesGreeksBatch.invokeExact(
                    (long) p.count(),
                    p.spot(), p.strike(), p.rate(), p.volatility(), p.timeToExpiry(), p.isCall(),
                    p.price(), p.delta(), p.gamma(), p.vega(), p.theta());
        } catch (Throwable t) {
            throw new RuntimeException("pm_black_scholes_greeks_batch failed", t);
        }
    }

    public void priceMonteCarlo(OptionPortfolioSoA p, int nPaths, long seed, MemorySegment outPrice) {
        try {
            pmMonteCarloBatch.invokeExact(
                    (long) p.count(),
                    nPaths,
                    seed,
                    p.spot(), p.strike(), p.rate(), p.volatility(), p.timeToExpiry(), p.isCall(),
                    outPrice);
        } catch (Throwable t) {
            throw new RuntimeException("pm_monte_carlo_batch failed", t);
        }
    }

    @Override
    public void close() {
        libraryArena.close();
    }
}
