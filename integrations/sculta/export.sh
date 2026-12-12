#!/bin/bash
set -euo pipefail
base="$(cd "$(dirname "$0")/../.." && pwd)/.runtime/providers"
engine="${VIEWSCULPT_PROVIDERS_DIR:-$base}/sculta/node_modules/.bin/sculta"
if [[ $# != 2 || "$2" != *.glb || -e "$2" ]]; then
  echo "Usage: bash integrations/sculta/export.sh source.sculta NEW.glb" >&2
  exit 2
fi
mkdir -p "$(dirname "$2")"
"$engine" eval --strict --critique --scene --out "$2" "$1"
