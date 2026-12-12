source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1
export VIEWSCULPT_2MV_DIR="${VIEWSCULPT_2MV_DIR:-$PWD/.runtime/models/2mv}"
export VIEWSCULPT_PROVIDERS_DIR="${VIEWSCULPT_PROVIDERS_DIR:-$PWD/.runtime/providers}"
