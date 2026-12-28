<#
.SYNOPSIS
    Runs PanamaMatrix CLI with JDK 25 Vector API, native access, and Generational ZGC.
#>
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$Candidates = @(
    $env:PANAMA_JDK_HOME,
    "C:\Users\HARSHAD\.jdks\jdk-25.0.2",
    "C:\Program Files\Java\jdk-26.0.1",
    $env:JAVA_HOME
) | Where-Object { $_ -and (Test-Path (Join-Path $_ "bin\java.exe")) }

$JdkHome = $null
$Major = 25
foreach ($c in $Candidates) {
    $releaseFile = Join-Path $c "release"
    if (Test-Path $releaseFile) {
        $rel = Get-Content $releaseFile -Raw
        if ($rel -match 'JAVA_VERSION="(\d+)' -and [int]$Matches[1] -ge 22) {
            $JdkHome = $c
            $Major = [int]$Matches[1]
            break
        }
    }
}
if (-not $JdkHome) {
    throw "JDK 22+ not found. Set PANAMA_JDK_HOME."
}
$Java = Join-Path $JdkHome "bin\java.exe"

# Generational ZGC flag: default in JDK 24+; explicitly opt in on JDK 21-23
$ZgcFlags = @("-XX:+UseZGC")
if ($Major -lt 24) {
    $ZgcFlags += "-XX:+ZGenerational"
}

& $Java --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED @ZgcFlags -jar (Join-Path $Root "target\panama-matrix.jar") @args
exit $LASTEXITCODE
