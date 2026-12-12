#!/bin/bash
# Isolated Apple Silicon benchmark environment, outside the package.
set -euo pipefail
base="$(cd "$(dirname "$0")/.." && pwd)/.runtime/models/2mv"
root="${VIEWSCULPT_2MV_DIR:-$base}"
mkdir -p "$root"
cd "$root"
fetch() {
  local name="$1" hash="$2" url="$3"
  if [[ ! -f "$name" ]]; then
    curl -fL --retry 3 -o "$name.part" "$url"
    printf '%s  %s\n' "$hash" "$name.part" | shasum -a 256 -c -
    mv "$name.part" "$name"
  else
    printf '%s  %s\n' "$hash" "$name" | shasum -a 256 -c -
  fi
}
rev=f8db63096c8282cb27354314d896feba5ba6ff8a
url=https://huggingface.co/tencent/Hunyuan3D-2mv/resolve/3a761b539b29fe4ff64714813aa9560fd66f5de0/hunyuan3d-dit-v2-mv
fetch config.yaml 315fd5bf601d1d103130b9fda202f1bd28eda495e68ed1621bc823d5519c5e5b "$url/config.yaml"
fetch source.zip 1be140879646034a98941e494072ce0ab26918fdc2fb59210443d56d41bc5622 "https://github.com/Tencent/Hunyuan3D-2/archive/$rev.zip"
fetch model.fp16.safetensors d36f5881bcdc56726b73e517cd444c13c60732431622da7268145355c8d38e9c "$url/model.fp16.safetensors"
if [[ ! -d tencent ]]; then
  unzip -q source.zip '*/hy3dgen/*' '*/LICENSE*' '*/requirements.txt'
  mv "Hunyuan3D-2-$rev" tencent
fi
if [[ ! -x env/bin/python ]]; then
  uv venv --python 3.12 env
fi
uv pip install --python env/bin/python torch==2.9.1 torchvision==0.24.1 \
  transformers==4.49.0 diffusers==0.32.2 huggingface-hub==0.36.2 \
  safetensors einops omegaconf scikit-image trimesh opencv-python-headless \
  psutil accelerate==1.16.0 pymeshlab fast-simplification mlx==0.32.5
