# PanamaMatrix — Off-Heap Quantitative Pricing Engine

**PanamaMatrix** is a high-performance quantitative finance pricing and risk engine built in **Java 25 LTS** using **Project Panama (Foreign Function & Memory API)**, the **JDK Vector API (`FloatVector.SPECIES_256` AVX2)**, a **lock-free off-heap Disruptor-style Ring Buffer**, direct **native C interop with zero JNI**, and **Generational ZGC**.

It prices a live portfolio of **100,000 derivatives** and computes all primary Greeks (**Delta, Gamma, Vega, Theta**) in **~0.97 ms** (>103M options/sec) on a single CPU core, allocates and strictly frees **2 GB of contiguous off-heap RAM** with instant OS reclamation (zero GC involvement), and ingests mock stock ticks at **1.55M+ ticks/sec** with **1.20 µs median latency**.

---

## Key Modules & 4-Week Roadmap

| Milestone | Deliverable | Implementation |
| :--- | :--- | :--- |
| **Week 1** | **Off-Heap Allocation & Scalar Baseline** | `ForeignMemoryManager` (`Arena` + `MemorySegment`) allocates a contiguous **2,048 MB** (536.87M `float32`) off-heap block with 32-byte AVX2 alignment and 64-bit offsets. `ScalarBaselineEngine` establishes the scalar `float[]` Black-Scholes, Greeks, SGEMM, and Monte Carlo baseline. |
| **Week 2** | **Vectorization (`SPECIES_256`) & Native C-Interop** | `VectorSimdEngine` & `FastMathSimd` vectorize `exp`, `log` (branchless bit normalization), `normPdf`, `normCdf`, `cosTwoPi`, Black-Scholes + Greeks, SGEMM, and antithetic Box-Muller Monte Carlo in 256-bit AVX2 lanes. `NativeMathLinker` binds directly to `native/panama_math.dll` (or `.so`/`.dylib`) via `Linker` & `SymbolLookup` — **zero JNI wrapper code**. |
| **Mid-Project Review** | **SIMD Audit & Memory Leak Check** | `SimdAudit` validates **5.13×** speedup on Black-Scholes + Greeks (**4.74×** on Monte Carlo) with numerical parity checked against scalar and analytical formulas. `MemoryAudit` probes OS kernel memory via Panama-bound `K32GetProcessMemoryInfo` (Windows) / `/proc/self/statm` (Linux) and proves the full **2,048 MB** returns immediately to the OS on `Arena.close()` without calling `System.gc()`. |
| **Week 3** | **Lock-Free Ring Buffer & Full Greeks** | `OffHeapRingBuffer` implements a cache-line-padded (128-byte spacing), power-of-2, SPSC Disruptor-style ring buffer in off-heap `MemorySegment` using `VarHandle` acquire/release ordering and packed 32-byte tick structs. `MarketDataPipeline` updates `OptionPortfolioSoA` spot prices in-place and triggers live SIMD Greeks recomputation (**Delta, Gamma, Vega, Theta**). |
| **Week 4** | **Generational ZGC & CLI Report** | `GcPauseMonitor` monitors ZGC Minor/Major Pauses & Cycles under 256 MB on-heap stress. `PanamaMatrixCli` and `PricingReport` provide a CLI supporting `all`, `memory-audit`, `simd-audit`, `greeks`, `stream`, `gc-check`, and `--json` output. |

---

## Verified Benchmark Results

Measured on **Windows 11 (amd64, 16 logical CPUs)**, **OpenJDK 25.0.2 LTS**, **Generational ZGC (`-XX:+UseZGC`)**, **MSVC 19.51 `/O2 /arch:AVX2 /fp:fast`**:

### 1. Week 1 & Mid-Project Review — 2 GB Off-Heap Allocation & OS Reclamation

```text
Contiguous Block  : 2048.0 MB (2,147,483,648 bytes, 536,870,912 float32 values)
Alloc + SIMD Fill : 840.10 ms  (2.56 GB/s write bandwidth)
Arena.close()     : 148.340 ms (NO System.gc() invoked)
Telemetry Source  : Win32 K32GetProcessMemoryInfo (Panama)
OS Working Set    : before 67.3 MB -> during 2139.4 MB (+2072.1 MB) -> after 91.4 MB (-2048.0 MB)
OS Private Commit : before 47.2 MB -> during 2101.5 MB (+2054.3 MB) -> after 49.5 MB (-2052.0 MB)
JVM Heap Used     : before 18.0 MB -> during 40.0 MB -> after 40.0 MB
Float Checksum    : YES [PASS] | Post-close Safety Throw: YES [PASS] | Leaked Off-Heap: 0 B [PASS]
OS Reclamation    : VERIFIED [PASS]
```

### 2. Week 2 & Mid-Project Review — SIMD Audit (Scalar Java vs AVX2 Vector API vs Native C)

| Kernel (single-core median) | Scalar Java | SIMD-256 (Off-Heap) | Native C (Panama Linker) | SIMD Speedup | Native Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Black-Scholes + Greeks (100k portfolio)** | 6.252 ms | **1.218 ms** | 3.841 ms | **5.13×** | 1.63× |
| **Monte Carlo (256 opt × 8,192 paths)** | 53.646 ms | **11.322 ms** | 30.804 ms | **4.74×** | 1.74× |
| **Matrix Multiply SGEMM (256 × 256)** | 6.706 ms | 1.980 ms | **1.170 ms** | 3.39× | **5.73×** |
| **Element-Wise Mul (1,024K floats)** | 0.798 ms | 1.002 ms | **0.764 ms** | 0.80× | 1.04× |

- **Black-Scholes + Greeks throughput:** Scalar `15.99M opt/s` · SIMD-256 **`82.10M opt/s`** (peaking at **`103.19M opt/s` / `0.969 ms`** in Week 3 warmed run) · Native C `26.04M opt/s`
- **SGEMM throughput:** Scalar `5.00 GFLOPS` · SIMD-256 `16.94 GFLOPS` · Native C **`28.67 GFLOPS`**
- **Numerical max abs error vs Scalar:** Black-Scholes + Greeks SIMD `1.83e-4`, Native `1.68e-4`
- **Why L1-tiling mattered:** Splitting Black-Scholes into 5 compact 256-float (1 KB) L1d-resident passes with branchless IEEE-754 bit normalization in `ln(x)` lets HotSpot C2 allocate all `FloatVector.SPECIES_256` values into YMM registers with **zero heap boxing** (dropping latency from `41.8 ms / 52.2 MB alloc` down to `1.22 ms / ~59 B alloc`).
- *Note on Element-Wise Mul:* On 1M contiguous floats, a trivial `a[i] * b[i]` loop is DRAM-bandwidth-bound and auto-vectorized by HotSpot C2 already.

### 3. Week 3 — Portfolio Risk & Lock-Free Market Data Pipeline

- **100,000-derivative portfolio (4.20 MB off-heap SoA, 32-byte aligned):** `0.969 ms` (`103,188,525 options/sec`)
- **Lock-Free Ring Buffer (`65,536 × 32-byte` slots, 2.00 MB off-heap):**
  - `200,000` ticks ingested in `128.34 ms` (**`1,558,395 ticks/sec`**), `198,304` live Greeks updates
  - Tick-to-apply latency: **`p50 = 1.20 µs`**, mean `114.70 µs`, p95 `348.00 µs`
  - Consumer heap allocation: `224,352 bytes` total across 200k ticks (~1.1 B/tick), `0` producer spin waits

### 4. Week 4 — Generational ZGC Pause-Time Audit

- Active collectors: `ZGC Minor Cycles`, `ZGC Minor Pauses`, `ZGC Major Cycles`, `ZGC Major Pauses`
- On-heap allocation stress: `256 MB` -> **41 pauses / 9 cycles**, **total pause time `1 ms`** across all 41 pauses (average **`~0.024 ms` / 24 µs**; `GarbageCollectionNotificationInfo.getDuration()` reports integer milliseconds, rounding sub-ms pauses to `0` or `1 ms`).

---

## Project Structure

```text
PanamaMatrix/
├── pom.xml                                  # Maven descriptor (Java 25 release, vector & ZGC flags)
├── build.ps1                                # Windows build: MSVC AVX2 DLL + javac + executable JAR
├── build.sh                                 # Linux/macOS build: cc -mavx2 -mfma shared lib + javac + JAR
├── run.ps1                                  # Windows launcher with Vector API, native-access & ZGC
├── native/
│   └── panama_math.c                        # Pure C AVX2-ready math library (zero JNI)
├── src/main/java/com/panamamatrix/
│   ├── memory/
│   │   ├── ForeignMemoryManager.java        # Arena + MemorySegment manager (32B SIMD alignment)
│   │   ├── OptionPortfolioSoA.java          # Off-heap Struct-of-Arrays portfolio layout
│   │   ├── NativeMemoryStats.java           # Win32 / Linux RSS & Commit probe via Panama
│   │   └── MemoryAudit.java                 # 2 GB allocation, SIMD fill & leak check
│   ├── simd/
│   │   ├── FastMathSimd.java                # Vectorized exp, log, normPdf, normCdf, cosTwoPi
│   │   ├── ScalarBaselineEngine.java        # Scalar float[] baseline (BS, Greeks, SGEMM, MC)
│   │   ├── VectorSimdEngine.java            # L1-tiled FloatVector.SPECIES_256 pricing engine
│   │   └── SimdAudit.java                   # Warmed-up Scalar vs SIMD-256 vs Native C audit
│   ├── interop/
│   │   └── NativeMathLinker.java            # Panama Linker + SymbolLookup downcalls (zero JNI)
│   ├── disruptor/
│   │   ├── OffHeapRingBuffer.java           # Lock-free cache-padded SPSC MemorySegment ring buffer
│   │   └── MarketDataPipeline.java          # Real-time tick ingestion -> in-place Greeks updates
│   ├── benchmark/
│   │   ├── GcPauseMonitor.java              # Generational ZGC pause/cycle monitor
│   │   ├── PricingReport.java               # Formatted ASCII & summary report renderer
│   │   └── BenchmarkSuite.java              # End-to-end 4-week runner (text & JSON output)
│   └── cli/
│       └── PanamaMatrixCli.java             # Command-line interface
└── src/test/java/com/panamamatrix/
    └── PanamaMatrixTests.java               # 11-test verification suite (math, parity, safety, ZGC)
```

---

## Build, Test & Run

### Prerequisites
- **JDK 25 LTS** (or JDK 22–26; JDK 21–23 require `-XX:+ZGenerational` in addition to `-XX:+UseZGC`, handled automatically by `run.ps1`)
- Optional native C compiler for `native/panama_math`:
  - **Windows:** MSVC Build Tools (`cl.exe` x64)
  - **Linux/macOS:** `gcc` or `clang`

### Windows (PowerShell)
```powershell
# Compile native/panama_math.dll, Java sources, executable JAR, and test suite
.\build.ps1

# Run verification tests (11/11 checks)
java --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED -XX:+UseZGC `
     -cp "target\classes;target\test-classes" com.panamamatrix.PanamaMatrixTests

# Run full 4-week suite (2 GB off-heap audit, SIMD audit, Greeks, Ring Buffer stream, ZGC report)
.\run.ps1 all
```

### Linux / macOS
```bash
chmod +x build.sh
./build.sh
java --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED -XX:+UseZGC \
     -cp "target/classes:target/test-classes" com.panamamatrix.PanamaMatrixTests
java --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED -XX:+UseZGC \
     -jar target/panama-matrix.jar all
```

### CLI Commands & Flags
```text
Commands:
  all             Run complete Week 1-4 suite and formatted report (default)
  memory-audit    Allocate contiguous off-heap RAM (default 2048 MB) and verify OS reclamation
  simd-audit      Compare Scalar Java vs FloatVector.SPECIES_256 vs Native C
  greeks          Compute portfolio fair value & Greeks (Delta, Gamma, Vega, Theta) off-heap
  stream          Run lock-free off-heap Ring Buffer market data ingestion pipeline
  gc-check        Audit Generational ZGC pause times on remaining on-heap allocations
  help            Display CLI help

Options:
  --portfolio N     Derivatives in portfolio (default: 100000)
  --alloc-mb N      Off-heap allocation size in MB (default: 2048)
  --mc-options N    Options priced in Monte Carlo benchmark (default: 256)
  --paths N         Monte Carlo paths per option (default: 8192)
  --ticks N         Mock stock ticks streamed through Ring Buffer (default: 200000)
  --iterations N    Measured benchmark iterations (default: 25)
  --gc-stress-mb N  On-heap stress allocation in MB for ZGC audit (default: 256)
  --json            Output structured JSON report (for `all`)
```

Example:
```powershell
.\run.ps1 all --portfolio 100000 --alloc-mb 2048 --ticks 200000
.\run.ps1 simd-audit --iterations 30
.\run.ps1 all --json
```

---

## Verification Suite (`PanamaMatrixTests`)

All **11/11** checks pass:
1. Off-heap 32-byte alignment, bounds enforcement (`IndexOutOfBoundsException`), use-after-close safety (`IllegalStateException`), and active byte accounting
2. `FastMathSimd` accuracy (`exp`, `log`, `normCdf`, `cosTwoPi`)
3. Black-Scholes Hull textbook reference (`S=K=100, r=0.05, σ=0.20, T=1.0`) and Put-Call Parity
4. Greeks (**Delta, Gamma, Vega, Theta**) verified against central finite differences
5. Scalar vs SIMD-256 parity across `10,003` options (including scalar tail)
6. Native C interop parity via Panama `Linker` (ABI v100, BS+Greeks, element-wise mul, `pm_dot`, `pm_sgemm`)
7. Monte Carlo convergence across Scalar, SIMD-256, and Native C
8. `OffHeapRingBuffer` FIFO ordering, wraparound across multiple revolutions, and full/empty backpressure semantics
9. `MarketDataPipeline` end-to-end ingestion & live Greeks updates
10. `MemoryAudit` OS reclamation proof (256 MB in tests, 2,048 MB in CLI) without `System.gc()`
11. Generational ZGC detection and pause audit

---

## Notes & Math Conventions
- **Black-Scholes Greeks:** European options; `Vega` reported both annualized (`∂V/∂σ`) and per 1% vol move (`Vega / 100`); `Theta` reported both annualized (`∂V/∂t`) and per calendar day (`Theta / 365`).
- **Native Access:** Project Panama's `SymbolLookup` and `Linker.downcallHandle` are restricted APIs in JDK 25; pass `--enable-native-access=ALL-UNNAMED` at runtime.
- **Generational ZGC:** On JDK 24+, `-XX:+UseZGC` uses Generational ZGC exclusively (the legacy `-XX:+ZGenerational` flag was removed in JDK 24).
