#!/usr/bin/env bash
# Usage: ./deploy.sh [--check | --apply | --uninstall]
# Deploy out/ as a separate component of the local Droidloom installation.
# --check (default) verifies the build and reports proposed changes.
# --apply backs up changed files and restarts the active Android session if needed.
# --uninstall removes only the standalone Teto component and restores the image core.
# Run as the desktop user. The installation step uses sudo.
set -euo pipefail
usage() { sed -n '2,/^set -/ { /^#/s/^# //p; }' "$0"; }
if (( $# > 1 )); then usage >&2; exit 2; fi
mode=--check
if (( $# )); then mode=$1; fi
case $mode in
    --check|--apply|--uninstall) ;;
    --help|-h) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
cd "$(dirname "$0")"
if [[ $mode == --uninstall ]]; then
    exec sudo /usr/bin/python3 -ISBu tools/standalone/deploy.py --uninstall
fi
if [[ ! -f out/build.lock || ! -f out/SHA256SUMS ]]; then
    echo 'Run ./build.sh first.' >&2
    exit 1
fi
exec 9<out/build.lock
flock -n 9 || { echo 'Another build or deployment is running.' >&2; exit 1; }
tools=tools/standalone
python3 -ISB "$tools/check-abi.py" out/libberberis_arm64.so
sudo /usr/bin/python3 -ISBu "$tools/deploy.py" "$mode"
