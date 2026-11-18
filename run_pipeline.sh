#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

ORIGINAL_NER="${ORIGINAL_NER:-datasets/ground_truth_ner.json}"
THREATPOST_URLS="${THREATPOST_URLS:-datasets/threatpost_urls.txt}"
OUTPUT_DIR="${OUTPUT_DIR:-pipeline_output}"
TASKS="${TASKS:-summarization qa}"
PROMPT_VERSION="${PROMPT_VERSION:-v2}"
CONDA_ENV="${CONDA_ENV:-halluvision-revision}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
SKIP_INSTALL="${SKIP_INSTALL:-1}"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --original-ner PATH       Ground truth NER json (default: $ORIGINAL_NER)
  --threatpost-urls PATH    Threatpost URLs txt (default: $THREATPOST_URLS)
  --output-dir PATH         Pipeline output dir (default: $OUTPUT_DIR)
  --tasks "a b"             LLM tasks (default: $TASKS)
  --prompt-version V        Summarization prompt version (default: $PROMPT_VERSION)
  --conda-env NAME          Conda env to activate (default: $CONDA_ENV)
  --python-version VER      Python version when creating env (default: $PYTHON_VERSION)
  --install                 pip install -r requirements.txt into the env
  -h, --help                Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --original-ner) ORIGINAL_NER="$2"; shift 2 ;;
        --threatpost-urls) THREATPOST_URLS="$2"; shift 2 ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        --tasks) TASKS="$2"; shift 2 ;;
        --prompt-version) PROMPT_VERSION="$2"; shift 2 ;;
        --conda-env) CONDA_ENV="$2"; shift 2 ;;
        --python-version) PYTHON_VERSION="$2"; shift 2 ;;
        --install) SKIP_INSTALL=0; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

if [[ -f .env ]]; then
    set -a

    source .env
    set +a
fi

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    echo "Error: OPENAI_API_KEY is not set. Export it or put it in .env" >&2
    exit 1
fi

CONDA_BASE="$(conda info --base 2>/dev/null || echo /opt/anaconda3)"

source "$CONDA_BASE/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "$CONDA_ENV"; then
    echo "[setup] creating conda env '$CONDA_ENV' (python=$PYTHON_VERSION)"
    conda create -y -n "$CONDA_ENV" "python=$PYTHON_VERSION"
    SKIP_INSTALL=0
fi
conda activate "$CONDA_ENV"

if [[ "$SKIP_INSTALL" != "1" ]]; then
    echo "[setup] installing requirements into '$CONDA_ENV'"
    pip install --quiet --upgrade pip
    pip install --quiet -r requirements.txt
fi

for f in "$ORIGINAL_NER" "$THREATPOST_URLS"; do
    if [[ ! -f "$f" ]]; then
        echo "Error: input file not found: $f" >&2
        exit 1
    fi
done

mkdir -p "$OUTPUT_DIR"

echo "[run] HalluVision pipeline starting"
echo "       original-ner    : $ORIGINAL_NER"
echo "       threatpost-urls : $THREATPOST_URLS"
echo "       output-dir      : $OUTPUT_DIR"
echo "       tasks           : $TASKS"

python3 main.py \
    --original-ner "$ORIGINAL_NER" \
    --threatpost-urls "$THREATPOST_URLS" \
    --output-dir "$OUTPUT_DIR" \
    --tasks $TASKS \
    --prompt-version "$PROMPT_VERSION"

echo "[done] results in $OUTPUT_DIR (see PIPELINE_REPORT.md)"
