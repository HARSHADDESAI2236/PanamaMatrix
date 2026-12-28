#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

OS="$(uname -s)"
if [[ "$OS" == "Darwin" ]]; then
  LIB_OUT="native/libpanama_math.dylib"
else
  LIB_OUT="native/libpanama_math.so"
fi

echo "[BUILD] Compiling native/panama_math.c -> $LIB_OUT"
ARCH_FLAGS="-O3 -ffast-math -shared -fPIC"
if [[ "$(uname -m)" == "x86_64" ]]; then
  ARCH_FLAGS="$ARCH_FLAGS -mavx2 -mfma"
fi
cc $ARCH_FLAGS -o "$LIB_OUT" native/panama_math.c -lm

rm -rf target
mkdir -p target/classes target/test-classes

echo "[BUILD] Compiling Java main sources..."
find src/main/java -name '*.java' > target/main_sources.txt
javac --release 25 --add-modules jdk.incubator.vector -Xlint:all,-incubating -d target/classes @target/main_sources.txt

jar --create --file target/panama-matrix.jar --main-class com.panamamatrix.cli.PanamaMatrixCli -C target/classes .

echo "[BUILD] Compiling tests..."
find src/test/java -name '*.java' > target/test_sources.txt
javac --release 25 --add-modules jdk.incubator.vector -cp target/classes -d target/test-classes @target/test_sources.txt

echo "[BUILD] Complete. Run with:"
echo "  java --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED -XX:+UseZGC -jar target/panama-matrix.jar all"
