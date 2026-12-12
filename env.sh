source .venv/bin/activate
if [ -z "${VIEWSCULPT_MODEL:-}" ]; then
  for package in "$PWD/../viewsculpt-data/models/moge2-vitl-normal-mixed.mlpackage" "$PWD/../single-view/study/m4/moge2-vitl-normal-mixed.mlpackage" "$HOME/.cache/viewsculpt/moge2-vitl-normal-mixed.mlpackage"; do
    if [ -d "$package" ]; then
      export VIEWSCULPT_MODEL="$package"
      break
    fi
  done
  unset package
fi
export OPENBLAS_NUM_THREADS=1
