#!/bin/bash
# Legacy single-provider installs share their release pins with the manager.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
base="$repo/.runtime/providers"
release="$repo/src/viewsculpt/release"
root="${VIEWSCULPT_PROVIDERS_DIR:-$base}"
mkdir -p "$root"
cd "$root"
case "${1:-}" in
  sculta|img2threejs) ;;
  *) echo "Usage: bash scripts/install_geometry.sh [sculta|img2threejs]" >&2; exit 2;;
esac
pin() {
  python3 - "$release" "$1" "$2" <<'PYTHON'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
spec = json.loads((root / "manifest.json").read_text())[sys.argv[2]]
key = sys.argv[3]
if key in spec:
    print(spec[key])
else:
    lock = json.loads((root / spec["lock"]).read_text())
    print(lock["packages"][""]["dependencies"][key])
PYTHON
}
tmp=$(mktemp -d ./install.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
if [[ "$1" == img2threejs ]]; then
  revision="$(pin img2threejs revision)"
  if [[ -e img2threejs ]]; then
    if [[ ! -f img2threejs/forge/next.py || "$(cat img2threejs/.revision 2>/dev/null)" != "$revision" ]]; then
      echo "Existing img2threejs directory does not match $revision. Preserving it." >&2
      exit 1
    fi
  else
    curl -fsSL --retry 3 "https://codeload.github.com/img2threejs/img2threejs/tar.gz/$revision" -o "$tmp/source.tgz"
    echo "$(pin img2threejs sha256)  $tmp/source.tgz" | shasum -a 256 -c -
    mkdir "$tmp/source"
    tar -xzf "$tmp/source.tgz" --strip-components=1 -C "$tmp/source"
    test -f "$tmp/source/forge/next.py"
    echo "$revision" > "$tmp/source/.revision"
    mv "$tmp/source" img2threejs
  fi
  npm install --prefix "$PWD/three-export" --no-fund --no-audit --ignore-scripts --save-exact "three@$(pin img2threejs three)" "esbuild@$(pin img2threejs esbuild)" "playwright-core@$(pin img2threejs playwright-core)"
else
  npm install --prefix "$PWD/sculta" --ignore-scripts --no-audit --no-fund --save-exact "sculta-3d@$(pin sculta sculta-3d)"
  curl -fsSL --retry 3 "$(pin sculta skill)" -o "$tmp/SKILL.md"
  echo "$(pin sculta sha256)  $tmp/SKILL.md" | shasum -a 256 -c -
  mv "$tmp/SKILL.md" sculta/SKILL.md
  sculta/node_modules/.bin/sculta version
fi
