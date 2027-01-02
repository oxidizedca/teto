#!/usr/bin/env bash
# Standalone Android 17 x86_64 translator. No Soong checkout or device required.
set -euo pipefail
cd "$(dirname "$0")"
tools=$PWD/tools/standalone
if [[ ! ${JOBS:-7} =~ ^[1-9][0-9]*$ ]]; then echo "JOBS must be positive" >&2; exit 2; fi
mkdir -p out
exec 9>out/build.lock
flock -n 9 || { echo "Another Teto build is running" >&2; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
python3 -B "$tools/prepare.py" "$@"
for arg in "$@"; do
    case "$arg" in --check|--prepare|-h|--help) exit 0 ;; esac
done
source "$tools/env.sh"
arch_env x86_64
crt
python3 -B "$tools/generate.py"
bash "$tools/hostgen.sh"
bash "$tools/support.sh"
python3 -B "$tools/build.py" "${cxx[@]}" --link "${ld[@]}"
ninja -C "$b/teto" -j "${JOBS:-7}"
name=libberberis_arm64.so
stage=$(mktemp -d "$root/out/.stage.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
llvm-strip-22 --strip-all "$b/teto/$name" -o "$stage/$name"
python3 -ISB "$tools/check-abi.py" "$stage/$name"
(cd "$stage" && sha256sum "$name" >SHA256SUMS)
mv "$stage/$name" "$stage/SHA256SUMS" out/
(cd out && sha256sum -c SHA256SUMS)
echo "Built $root/out/$name"
