#!/usr/bin/env bash
# Source this file from any clone. Reuse the team's environment; install nothing.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo 'Source this script: source scripts/use_shared_environment.sh [shared-tool-root]' >&2
    exit 2
fi

_roof_use_shared() {
    local shared_root=${1:-/rcp-scratch/students/giovanni_matteo_emma/.santanto}
    local login_name
    login_name=$(id -un) || return
    if [[ ! -x "$shared_root/envs/roof-segmentation/bin/python" || ! -r "$shared_root/envs/roof-segmentation/bin/activate" ]]; then
        echo "Shared environment is missing or inaccessible: $shared_root/envs/roof-segmentation" >&2
        return 1
    fi
    if [[ ! -r "$shared_root/models/sam_vit_b_01ec64.pth" ]]; then
        echo "Shared SAM checkpoint is missing or unreadable: $shared_root/models/sam_vit_b_01ec64.pth" >&2
        return 1
    fi
    # Per-user scratch caches avoid ownership collisions in compiled kernels and
    # temporary files, while Python packages, weights and labels remain shared.
    mkdir -p "$shared_root/cache-$login_name" "$shared_root/tmp-$login_name" || return
    export ROOF_TOOL_ROOT="$shared_root"
    export ROOF_VENV="$shared_root/envs/roof-segmentation"
    export ROOF_DATA_ROOT="${ROOF_DATA_ROOT:-/rcp-scratch/students/giovanni_matteo_emma/swissimage_20000}"
    export ROOF_SAM_CHECKPOINT="$shared_root/models/sam_vit_b_01ec64.pth"
    export ROOF_ANNOTATION_ROOT="$shared_root/manual_annotations"
    export ROOF_SSH_HOST="$login_name@dhlabsrv1.epfl.ch"
    export XDG_CACHE_HOME="$shared_root/cache-$login_name"
    export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
    export UV_CACHE_DIR="$XDG_CACHE_HOME/uv"
    export UV_LINK_MODE=copy
    export TORCH_HOME="$XDG_CACHE_HOME/torch"
    export HF_HOME="$XDG_CACHE_HOME/huggingface"
    export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
    export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
    export TMPDIR="$shared_root/tmp-$login_name"
    source "$ROOF_VENV/bin/activate" || return
    printf 'Shared Python: %s\nShared annotations: %s\n' "$ROOF_VENV/bin/python" "$ROOF_ANNOTATION_ROOT"
}
_roof_use_shared "$@"
_roof_shared_result=$?
unset -f _roof_use_shared
return "$_roof_shared_result"
