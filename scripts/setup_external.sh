#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p external/reference_repos
clone() {
  if [ -d "$2/.git" ]; then echo "exists: $2"; else git clone --quiet "$1" "$2"; fi
  git -C "$2" checkout --quiet "$3"
  echo "$2 at $(git -C "$2" rev-parse HEAD)"
}
clone https://github.com/shizenglin/Measure-and-Control-Spectral-Bias.git external/original_repo ed2d37185dc94a7cd78656d19fed28b29ba0b1b8
clone https://github.com/DmitryUlyanov/deep-image-prior.git external/reference_repos/deep-image-prior 042e0d4c1e93f4b1eb0932781de55b8cff5e0f40
echo "Now run:  export DIP_ROOT=\"$(pwd)/external\""
