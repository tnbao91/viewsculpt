#!/bin/bash
set -euo pipefail
base="$(cd "$(dirname "$0")/../.." && pwd)/.runtime/providers"
managed="${VIEWSCULPT_HOME:-$HOME/.local/share/viewsculpt}/current/providers"
if [[ -d "$managed" ]]; then base="$managed"; fi
source_dir="${VIEWSCULPT_PROVIDERS_DIR:-$base}/img2threejs"
if [[ $# == 0 ]]; then
  echo "$source_dir"
  exit 0
fi
script="$1"
shift
exec python3 "$source_dir/forge/$script" "$@"
