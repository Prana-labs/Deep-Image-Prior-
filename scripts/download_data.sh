#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
get() {
  if [ ! -f "$2" ]; then curl -L -f --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"; fi
  got=$( (sha256sum "$2" 2>/dev/null || shasum -a 256 "$2") | cut -d' ' -f1)
  if [ "$got" = "$3" ]; then echo "OK   $2"; else echo "SHA-256 MISMATCH for $2: $got (expected $3)"; exit 1; fi
}
get https://www.agl.uh.edu/downloads/segy_depth/SYNTHETIC.segy Marmousi2_Research/dataset/raw/SYNTHETIC.segy \
    073e9e853a1479391931f006379addbd4bc07212e920e370266a44968971b6d8
get https://cotuit.er.usgs.gov/Data/1978-015-FA/SE/001/39/CSDS32_1.SGY Line32_Research/dataset/raw/CSDS32_1.SGY \
    784dcbe1d00cfb02b9197912e6365c7c21e5a2af1d8d12e0d1b4cf57d611ac53
