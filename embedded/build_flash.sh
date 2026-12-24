#!/bin/bash
# Compile the benchmark for the ESP32-H2 and (with "flash") upload it. Usage: bash embedded/build_flash.sh [flash] [PORT]
V3="$(cd "$(dirname "$0")/.." && { pwd -W 2>/dev/null || pwd; })"   # repository root
TOOLS="${ARDUINO_TOOLS:-$V3/tools}"                # folder with arduino-cli, arduino-data, arduino-dl, arduino-user
# The toolchain has header paths that exceed the 260-character Windows limit below the tools folder; a temporary
# drive letter (removed with "subst T: /D", gone after logoff) shortens them. Nothing is copied.
if [ ! -d "T:/arduino-data" ]; then cmd //c "subst T: $(cygpath -w "$TOOLS")"; fi
export ARDUINO_DIRECTORIES_DATA="T:/arduino-data"
export ARDUINO_DIRECTORIES_DOWNLOADS="T:/arduino-dl"
export ARDUINO_DIRECTORIES_USER="T:/arduino-user"
export ARDUINO_UPDATER_ENABLE_NOTIFICATION=false
CLI="T:/arduino-cli/arduino-cli.exe"
FQBN="${FQBN:-esp32:esp32:esp32h2:CDCOnBoot=cdc,PartitionScheme=huge_app}"
OPT="${OPT:--O2}"
"$CLI" compile --fqbn "$FQBN" --build-path "$V3/embedded/build" \
  --build-property "compiler.optimization_flags=$OPT" --build-property "compiler.optimization_flags.release=$OPT" \
  "$V3/embedded/diag_bench" 2>&1 | tail -${TAILN:-25}
st=${PIPESTATUS[0]}
if [ "$st" != "0" ]; then echo "COMPILE FAILED ($st)"; exit 1; fi
if [ "$1" == "flash" ]; then
  "$CLI" upload --fqbn "$FQBN" --input-dir "$V3/embedded/build" -p "${2:-COM3}" 2>&1 | tail -12
fi
