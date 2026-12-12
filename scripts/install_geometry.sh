#!/bin/bash
# Pin the original authoring tools outside the evaluator.
set -euo pipefail
base="$(cd "$(dirname "$0")/.." && pwd)/.runtime/providers"
root="${VIEWSCULPT_PROVIDERS_DIR:-$base}"
mkdir -p "$root"
cd "$root"
case "${1:-}" in
  sculta|img2threejs) ;;
  *) echo "Usage: bash scripts/install_geometry.sh [sculta|img2threejs]" >&2; exit 2;;
esac
tmp=$(mktemp -d ./install.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
if [[ "${1:-}" != sculta ]]; then
  revision=fe2b55080d5413cfd7adfa46168e8afca69e493a
  if [[ -e img2threejs ]]; then
    if [[ ! -f img2threejs/forge/next.py || "$(cat img2threejs/.revision 2>/dev/null)" != "$revision" ]]; then
      echo "Existing img2threejs directory does not match $revision. Preserving it." >&2
      exit 1
    fi
  else
    curl -fsSL --retry 3 "https://codeload.github.com/img2threejs/img2threejs/tar.gz/$revision" -o "$tmp/source.tgz"
    echo "1073a6e00486b93ba21c538e83a803e583cf72daae5dd95a66dd23713eac7742  $tmp/source.tgz" | shasum -a 256 -c -
    mkdir "$tmp/source"
    tar -xzf "$tmp/source.tgz" --strip-components=1 -C "$tmp/source"
    test -f "$tmp/source/forge/next.py"
    echo "$revision" > "$tmp/source/.revision"
    mv "$tmp/source" img2threejs
  fi
  npm install --prefix "$PWD/three-export" --no-fund --no-audit --ignore-scripts --save-exact three@0.187.0 esbuild@0.28.2 playwright-core@1.66.0
fi
if [[ "${1:-}" != img2threejs ]]; then
  npm install --prefix "$PWD/sculta" --ignore-scripts --no-audit --no-fund --save-exact sculta-3d@0.4.6
  curl -fsSL --retry 3 https://raw.githubusercontent.com/wrong-nebula/sculta/837361a985f43249777c91a2c88776344735c15d/SKILL.md -o "$tmp/SKILL.md"
  echo "29b45e58aa73bebe97b0c96e725e5e3f7d98b85e82de0e58988a85c6abb9a017  $tmp/SKILL.md" | shasum -a 256 -c -
  mv "$tmp/SKILL.md" sculta/SKILL.md
  sculta/node_modules/.bin/sculta version
fi
