<#
.SYNOPSIS
    Builds PanamaMatrix: native AVX2 C library (panama_math.dll), Java 25 classes,
    executable JAR (target\panama-matrix.jar), and compiled test suite.
#>
param(
    [switch]$SkipNative,
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

# 1. Locate JDK 25+
$JdkHome = $null
$Candidates = @(
    $env:PANAMA_JDK_HOME,
    "C:\Users\HARSHAD\.jdks\jdk-25.0.2",
    "C:\Program Files\Java\jdk-26.0.1",
    $env:JAVA_HOME
) | Where-Object { $_ -and (Test-Path (Join-Path $_ "bin\javac.exe")) }

foreach ($c in $Candidates) {
    $releaseFile = Join-Path $c "release"
    if (Test-Path $releaseFile) {
        $rel = Get-Content $releaseFile -Raw
        if ($rel -match 'JAVA_VERSION="(\d+)' -and [int]$Matches[1] -ge 22) {
            $JdkHome = $c
            break
        }
    }
}
if (-not $JdkHome) {
    throw "JDK 22+ (recommended JDK 25 LTS) not found. Set PANAMA_JDK_HOME."
}
$Javac = Join-Path $JdkHome "bin\javac.exe"
$Jar = Join-Path $JdkHome "bin\jar.exe"
Write-Host "[BUILD] Using JDK: $JdkHome" -ForegroundColor Cyan

# 2. Build Native C Library (panama_math.dll) via MSVC x64 with AVX2 optimization (zero JNI!)
if (-not $SkipNative) {
    $VcVars = @(
        "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvarsx86_amd64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1

    if ($VcVars) {
        Write-Host "[BUILD] Compiling native\panama_math.c -> native\panama_math.dll (MSVC /O2 /arch:AVX2 /fp:fast)..." -ForegroundColor Cyan
        $CmdExe = "C:\Windows\System32\cmd.exe"
        $NativeDir = Join-Path $Root "native"
        $ScopeSdk = "C:\Program Files\Microsoft Visual Studio\18\Community\SDK\ScopeCppSDK\vc15"
        $BuildToolsVc = "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Tools\MSVC\14.51.36231"
        if (Test-Path (Join-Path $ScopeSdk "SDK\include\ucrt\math.h")) {
            $ExtraInc = "/I`"$ScopeSdk\SDK\include\ucrt`" /I`"$ScopeSdk\SDK\include\shared`" /I`"$ScopeSdk\SDK\include\um`""
            $ExtraLib = "/link /LIBPATH:`"$ScopeSdk\SDK\lib`" /LIBPATH:`"$ScopeSdk\VC\lib`" /LIBPATH:`"$BuildToolsVc\lib\x64`""
            & $CmdExe /c "`"$VcVars`" >nul 2>&1 && cd /d `"$NativeDir`" && cl.exe /nologo /O2 /arch:AVX2 /fp:fast $ExtraInc /LD /Fe:panama_math.dll panama_math.c $ExtraLib"
        } else {
            & $CmdExe /c "`"$VcVars`" >nul 2>&1 && cd /d `"$NativeDir`" && cl.exe /nologo /O2 /arch:AVX2 /fp:fast /LD /Fe:panama_math.dll panama_math.c"
        }
        if ($LASTEXITCODE -ne 0) {
            throw "Native C compilation failed with exit code $LASTEXITCODE"
        }
        # Clean MSVC intermediate artifacts (.obj, .exp, .lib)
        Remove-Item -Path (Join-Path $NativeDir "panama_math.obj"), (Join-Path $NativeDir "panama_math.exp"), (Join-Path $NativeDir "panama_math.lib") -ErrorAction SilentlyContinue
        Write-Host "[BUILD] Built native\panama_math.dll" -ForegroundColor Green
    } else {
        Write-Warning "MSVC Build Tools not found; skipping panama_math.dll compilation."
    }
}

# 3. Compile Java 25 main sources
$ClassesDir = Join-Path $Root "target\classes"
$TestClassesDir = Join-Path $Root "target\test-classes"
if (Test-Path (Join-Path $Root "target")) {
    Remove-Item -Recurse -Force (Join-Path $Root "target")
}
New-Item -ItemType Directory -Force -Path $ClassesDir | Out-Null

$MainSources = Get-ChildItem -Path (Join-Path $Root "src\main\java") -Recurse -Filter "*.java" | Select-Object -ExpandProperty FullName
Write-Host "[BUILD] Compiling $($MainSources.Count) Java main source files..." -ForegroundColor Cyan
& $Javac --release 25 --add-modules jdk.incubator.vector -Xlint:all,-incubating -d $ClassesDir $MainSources
if ($LASTEXITCODE -ne 0) {
    throw "Java main compilation failed with exit code $LASTEXITCODE"
}

# 4. Package executable JAR
$JarPath = Join-Path $Root "target\panama-matrix.jar"
& $Jar --create --file $JarPath --main-class com.panamamatrix.cli.PanamaMatrixCli -C $ClassesDir .
if ($LASTEXITCODE -ne 0) {
    throw "JAR packaging failed with exit code $LASTEXITCODE"
}
Write-Host "[BUILD] Packaged $JarPath" -ForegroundColor Green

# 5. Compile test suite
if (-not $SkipTests) {
    New-Item -ItemType Directory -Force -Path $TestClassesDir | Out-Null
    $TestSources = Get-ChildItem -Path (Join-Path $Root "src\test\java") -Recurse -Filter "*.java" | Select-Object -ExpandProperty FullName
    if ($TestSources.Count -gt 0) {
        Write-Host "[BUILD] Compiling $($TestSources.Count) Java test source file(s)..." -ForegroundColor Cyan
        & $Javac --release 25 --add-modules jdk.incubator.vector -cp $ClassesDir -d $TestClassesDir $TestSources
        if ($LASTEXITCODE -ne 0) {
            throw "Java test compilation failed with exit code $LASTEXITCODE"
        }
    }
}

Write-Host "[BUILD] PanamaMatrix build complete." -ForegroundColor Green
