#!/usr/bin/env bash
# Load a recipe, resolve the launch environment, and run vLLM (bare or docker).
#
#   ./serve.sh RECIPE=<recipe> [MODE=bare|docker] [PRINT=1] [KEY=value ...]
#
# A recipe is shell KEY=value lines; it may source a shared layer under lib/
# with `source "$RD_REPO/lib/<name>.env"`. Precedence, lowest to highest:
# shared layer < recipe < caller environment < trailing KEY=value arguments.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export RD_REPO=$REPO

die() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 1
}

usage() {
    cat >&2 <<'EOF'
usage: ./serve.sh RECIPE=<recipe> [MODE=bare|docker] [PRINT=1] [KEY=value ...]

  RECIPE    recipes/<family>/<model>/<quant>_<parallelism>[_<variant>].env
            or a unique bare name such as awq-w4a16_tp4_mtp2
  MODE      bare (default) or docker
  PRINT=1   print the resolved plan, launch nothing
  KEY=value override a recipe key (highest precedence)
  --help    this text

  bare:   VLLM_TREE=/path/to/vllm-rdna VENV=/path/to/venv MODEL=/path/ckpt
  docker: MODEL=/path/ckpt IMAGE=ghcr.io/opengfx1030/vllm-rdna:nightly
EOF
}

recipe=""
print=${PRINT:-0}
mode=${MODE:-bare}
declare -a overrides=()
for arg in "$@"; do
    case $arg in
        RECIPE=*) recipe=${arg#RECIPE=} ;;
        MODE=*) mode=${arg#MODE=} ;;
        PRINT=1 | --dry-run | -n) print=1 ;;
        -h | --help) usage; exit 0 ;;
        -*) usage; die "unknown option '$arg'" ;;
        *=*) overrides+=("$arg") ;;
        *)
            [[ -z $recipe ]] || { usage; die "unexpected argument '$arg'"; }
            recipe=$arg
            ;;
    esac
done
[[ -n $recipe ]] || { usage; die 'RECIPE=<recipe> is required'; }
case $print in 0 | 1) ;; *) die 'PRINT must be 1 or 0' ;; esac
case $mode in bare | docker) ;; *) die 'MODE must be bare or docker' ;; esac

# --- resolve the recipe ----------------------------------------------------
recipe_file=""
for cand in "$recipe" "$REPO/$recipe" "$REPO/${recipe%.env}.env" \
    "$REPO/recipes/$recipe" "$REPO/recipes/${recipe%.env}.env"; do
    if [[ -f $cand ]]; then
        recipe_file=$cand
        break
    fi
done
if [[ -z $recipe_file ]]; then
    if [[ $recipe == */* ]]; then
        die "no such recipe: $recipe"
    fi
    mapfile -t hits < <(find "$REPO/recipes" -type f -name "${recipe%.env}.env" | sort)
    case ${#hits[@]} in
        1) recipe_file=${hits[0]} ;;
        0) die "unknown recipe '$recipe' (no match under $REPO/recipes)" ;;
        *)
            printf 'ERROR: recipe name "%s" is ambiguous:\n' "$recipe" >&2
            printf '  %s\n' "${hits[@]}" >&2
            exit 1
            ;;
    esac
fi
[[ -f $recipe_file ]] || die "no such recipe: $recipe"
recipe_file=$(cd "$(dirname "$recipe_file")" && pwd)/$(basename "$recipe_file")
case $recipe_file in
    "$REPO"/recipes/*.env) ;;
    *) die "recipe must live under $REPO/recipes (got $recipe_file)" ;;
esac

# --- overrides are in effect while the recipe is sourced -------------------
for ov in "${overrides[@]}"; do
    name=${ov%%=*}
    value=${ov#*=}
    [[ $name =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || die "bad override '$ov' (expected KEY=value)"
    printf -v "$name" '%s' "$value"
done

# --- chain: layers first, the recipe last ----------------------------------
declare -a chain=()
declare -A seen=()
load_chain() {
    local file=$1 parent
    [[ -n ${seen[$file]:-} ]] && return 0
    seen[$file]=1
    while IFS= read -r parent; do
        [[ -z $parent ]] || load_chain "$REPO/$parent"
    done < <(sed -nE 's|^[[:space:]]*source[[:space:]]+"?\$RD_REPO/([^"[:space:]]+)"?.*|\1|p' "$file")
    chain+=("$file")
}
load_chain "$recipe_file"

# --- snapshot the caller's values so its environment wins over recipes -----
declare -a keys=()
mapfile -t keys < <(
    grep -hE '^[[:space:]]*[A-Za-z_][A-Za-z0-9_]*=' "${chain[@]}" |
        sed -E 's/^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)=.*/\1/' |
        sort -u
)
declare -A saved=()
for key in "${keys[@]}"; do
    if [[ -v $key ]]; then saved[$key]=${!key}; fi
done

for file in "${chain[@]}"; do
    # shellcheck disable=SC1090
    source "$file"
done
for key in "${!saved[@]}"; do printf -v "$key" '%s' "${saved[$key]}"; done
for ov in "${overrides[@]}"; do
    name=${ov%%=*}
    value=${ov#*=}
    printf -v "$name" '%s' "$value"
    keys+=("$name")
done

# Names the launcher itself sets; printed and passed to docker even though no
# recipe assigns them. Only variables in this list or assigned by the chain are
# propagated, so a caller's unrelated environment never leaks into the plan.
launcher_env=(
    LD_LIBRARY_PATH ROCM_HOME ROCM_PATH HIP_PATH HIP_ROOT_DIR PYTHONPATH
    HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_TOKEN HF_HOME HIP_VISIBLE_DEVICES
    VLLM_WORKER_MULTIPROC_METHOD GPU_MAX_HW_QUEUES ROCPROFILER_REGISTER_ENABLED
    VLLM_ROCM_USE_AITER VLLM_ROCM_USE_AITER_MOE TORCH_BLAS_PREFER_HIPBLASLT
    VLLM_BATCH_INVARIANT TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR TORCH_EXTENSIONS_DIR
    VLLM_USE_RDNA2_FA VLLM_FA_RDNA2_GQA_DECODE VLLM_FA_RDNA2_GQA_MODE
    FLASH_ATTENTION_TRITON_AMD_ENABLE
    PYTORCH_TUNABLEOP_ENABLED PYTORCH_TUNABLEOP_TUNING PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED
    PYTORCH_TUNABLEOP_FILENAME VLLM_TUNED_CONFIG_FOLDER VLLM_PLE_CPU_OFFLOAD
    VLLM_PLE_OFFLOAD_READY_TIMEOUT VLLM_PLE_QUANT_DIR VLLM_PP_LAYER_PARTITION
    PYTORCH_CUDA_ALLOC_CONF VLLM_USE_RUST_FRONTEND VLLM_RUST_FRONTEND_PATH
    VLLM_RDNA2_W4A8_SDOT4 VLLM_RDNA_AR VLLM_RDNA_AR_TWOSHOT_KB
    VLLM_INKLING2_LOOPCD_ALPHA VLLM_INKLING2_LOOPCD_MODE VLLM_INKLING2_LOOPCD_ADAPTIVE
    VLLM_INKLING2_LOOPCD_BETA VLLM_INKLING2_LOOPCD_BLEND_BLOCKS VLLM_INKLING2_LOOPCD_WEAK_PASS
)

env_names() {
    {
        printf '%s\n' "${launcher_env[@]}"
        printf '%s\n' "${keys[@]}"
    } | while IFS= read -r name; do
        case $name in
            RDNA_AR | TUNABLEOP) continue ;;
        esac
        case $name in
            VLLM_* | NCCL_* | RCCL_* | HSA_* | TORCH_* | PYTORCH_* | OMP_* | PYTHON* | \
                TOKENIZERS_* | FLASH_* | HIP_* | ROCM_* | RDNA_* | GPU_* | TRITON_* | \
                HF_* | TRANSFORMERS_* | TUNABLEOP* | TUNEOP_* | ROCPROFILER_* | LD_LIBRARY_PATH)
                if [[ -v $name ]]; then printf '%s\n' "$name"; fi
                ;;
        esac
    done | sort -u
}

# --- export the environment knobs only ------------------------------------
for key in "${keys[@]}"; do
    case $key in
        RDNA_AR | TUNABLEOP) continue ;;
    esac
    case $key in
        VLLM_* | NCCL_* | RCCL_* | HSA_* | TORCH_* | PYTORCH_* | OMP_* | PYTHON* | \
            TOKENIZERS_* | FLASH_* | HIP_* | ROCM_* | RDNA_* | GPU_* | TRITON_* | \
            HF_* | TRANSFORMERS_* | TUNABLEOP* | TUNEOP_*)
            if [[ -v $key ]]; then export "${key?}"; fi
            ;;
    esac
done

# --- defaults --------------------------------------------------------------
MODEL=${MODEL:-}
SERVED_NAME=${SERVED_NAME:-}
SEQS=${SEQS:-8}
MAXBAT=${MAXBAT:-}
if [[ -z $MAXBAT ]]; then
    # A prefill chunk ends on a mamba state block boundary: the attention page
    # is 1024 tokens for FP16 KV, 2048 for packed KV + FP16 SSM, 3072 for
    # packed KV + FP32 SSM. Two blocks per step keeps two requests prefilling.
    case ${EXTRA_ARGS:-} in
        *int4_fp16_block*)
            if [[ ${EXTRA_ARGS:-} == *"--mamba-ssm-cache-dtype float16"* ]]; then
                MAXBAT=4096
            else
                MAXBAT=6144
            fi
            ;;
        *) MAXBAT=2048 ;;
    esac
fi
MAXLEN=${MAXLEN:-}
MIN_MAXLEN=${MIN_MAXLEN:-}
KV=${KV:-}
GMEM=${GMEM:-}
HOST=${HOST-127.0.0.1}
PORT=${PORT:-18094}
TP=${TP:-4}
PP=${PP:-1}
PP_PARTITION=${PP_PARTITION:-}
BLOCK_SIZE=${BLOCK_SIZE:-}
LPTH=${LPTH:-}
PREFILL_INTERVAL=${PREFILL_INTERVAL:-}
DIST_TIMEOUT=${DIST_TIMEOUT:-}
SERVE_ENTRY=${SERVE_ENTRY:-cli}
COMPILE_MODE=${COMPILE_MODE:-}
CG_MODE=${CG_MODE:-FULL_AND_PIECEWISE}
CG_CAPTURE_SIZES=${CG_CAPTURE_SIZES:-1}
CG_EXTRA=${CG_EXTRA:-}
COMPILATION_CONFIG=${COMPILATION_CONFIG:-}
EAGER=${EAGER:-0}
TUNED_CONFIG=${TUNED_CONFIG:-0}
ATTN=${ATTN:-fa}
FEATURES=${FEATURES:-}
REQUIRED_VARS=${REQUIRED_VARS:-}
MTP=${MTP:-0}
EXTRA_ARGS=${EXTRA_ARGS:-}
SPEC_CONFIG=${SPEC_CONFIG:-}
CG_SIZES=${CG_SIZES:-}
REPLAYSSM_STATE_DTYPE=${REPLAYSSM_STATE_DTYPE:-}
ENABLE_PREFIX_CACHING=${ENABLE_PREFIX_CACHING:-1}
LIMIT_MM_PER_PROMPT=${LIMIT_MM_PER_PROMPT:-'{"image":1}'}
MM_PROCESSOR_KWARGS=${MM_PROCESSOR_KWARGS:-'{"max_pixels":1605632}'}
PLE=${PLE:-}
PLE_QUANT_DIR=${PLE_QUANT_DIR:-${VLLM_PLE_QUANT_DIR:-}}
PCI_BUSES=${PCI_BUSES:-}
P2P=${P2P:-1}
ALLOC_CONF=${ALLOC_CONF:-}
W4A8=${W4A8:-}
RDNA_AR=${RDNA_AR:-}
RUST_FRONTEND=${RUST_FRONTEND:-0}
MTP_DYNAMIC_MODE=${MTP_DYNAMIC_MODE:-static}
MTP_DYNAMIC_SCHEDULE=${MTP_DYNAMIC_SCHEDULE:-}
MTP_ADAPTIVE_OPTIONS=${MTP_ADAPTIVE_OPTIONS:-'{}'}
CG_PREFILL_SIZES=${CG_PREFILL_SIZES:-}
CG_DECODE_REQ_SIZES=${CG_DECODE_REQ_SIZES:-}
DECODE_STALL_MS=${DECODE_STALL_MS:-}
DECODE_SHARE=${DECODE_SHARE:-}
DECODE_STALL_MAX_OVERHEAD=${DECODE_STALL_MAX_OVERHEAD:-}
DECODE_STALL_FIT_ALL=${DECODE_STALL_FIT_ALL:-}
# Legacy env spellings stay accepted; the CLI keys win and reach the child.
DECODE_STALL_MS=${DECODE_STALL_MS:-${VLLM_RDNA_DECODE_STALL_MS:-}}
DECODE_SHARE=${DECODE_SHARE:-${VLLM_RDNA_DECODE_SHARE:-}}
DECODE_STALL_MAX_OVERHEAD=${DECODE_STALL_MAX_OVERHEAD:-${VLLM_DECODE_STALL_MAX_OVERHEAD:-}}
DECODE_STALL_FIT_ALL=${DECODE_STALL_FIT_ALL:-${VLLM_DECODE_STALL_FIT_ALL:-}}
unset VLLM_RDNA_DECODE_STALL_MS VLLM_RDNA_DECODE_SHARE \
    VLLM_DECODE_STALL_MAX_OVERHEAD VLLM_DECODE_STALL_FIT_ALL
IMAGE=${IMAGE:-ghcr.io/opengfx1030/vllm-rdna:nightly}

# --- checks ----------------------------------------------------------------
[[ -n $MODEL ]] || die 'MODEL=/path/to/checkpoint is required'
for rv in $REQUIRED_VARS; do
    [[ -n ${!rv:-} ]] || die "$rv is required by recipe '$(basename "$recipe_file")'"
done
[[ -n $KV || -n $GMEM ]] || die 'recipe sets neither KV nor GMEM'
[[ $KV != auto || -n $GMEM ]] || die 'KV=auto needs GMEM=<fraction>'
if [[ -n $MIN_MAXLEN && -n $MAXLEN ]] && ((MAXLEN < MIN_MAXLEN)); then
    die "MAXLEN=$MAXLEN is below the $MIN_MAXLEN floor required by this recipe"
fi

# --- recipe aliases --------------------------------------------------------
# W4A8 and RDNA_AR are the recipe-facing names; the env vars stay overridable.
[[ -n ${W4A8:-} ]] && export VLLM_RDNA2_W4A8_SDOT4=${VLLM_RDNA2_W4A8_SDOT4:-$W4A8}
[[ -n ${RDNA_AR:-} ]] && export VLLM_RDNA_AR=${VLLM_RDNA_AR:-$RDNA_AR}

# --- PLE n-gram table ------------------------------------------------------
if [[ -z $PLE ]]; then
    if [[ -n $PLE_QUANT_DIR && ${VLLM_PLE_CPU_OFFLOAD:-0} == 1 ]]; then
        PLE=int4-disk
    elif [[ -n $PLE_QUANT_DIR ]]; then
        PLE=int4
    else
        PLE=bf16
    fi
fi
case $PLE in
    bf16)
        unset VLLM_PLE_QUANT_DIR VLLM_PLE_CPU_OFFLOAD
        PLE_QUANT_DIR=
        ;;
    int4 | int4-disk)
        [[ -n $PLE_QUANT_DIR ]] || die "PLE=$PLE needs PLE_QUANT_DIR=/path/to/ples_int4"
        if ((print == 0)); then
            [[ -f $PLE_QUANT_DIR/META.json ]] || die "PLE_QUANT_DIR=$PLE_QUANT_DIR has no META.json"
        fi
        export VLLM_PLE_QUANT_DIR=$PLE_QUANT_DIR
        if [[ $PLE == int4-disk ]]; then
            export VLLM_PLE_CPU_OFFLOAD=1
            export VLLM_PLE_OFFLOAD_READY_TIMEOUT=${VLLM_PLE_OFFLOAD_READY_TIMEOUT:-3600}
        else
            unset VLLM_PLE_CPU_OFFLOAD
        fi
        ;;
    exl3 | hi2-disk)
        unset VLLM_PLE_QUANT_DIR
        PLE_QUANT_DIR=
        export VLLM_PLE_CPU_OFFLOAD=1
        export VLLM_PLE_OFFLOAD_READY_TIMEOUT=${VLLM_PLE_OFFLOAD_READY_TIMEOUT:-3600}
        ;;
    engram-disk)
        unset VLLM_PLE_QUANT_DIR VLLM_PLE_CPU_OFFLOAD
        PLE_QUANT_DIR=
        engram_disk=1
        ;;
    *) die "PLE must be bf16, int4, int4-disk, exl3, hi2-disk or engram-disk (got '$PLE')" ;;
esac
engram_disk=${engram_disk:-0}

# P2P=0 disables PCIe peer-to-peer entirely (rdna_ar off, RCCL over SHM).
case $P2P in
    1) ;;
    0) export VLLM_RDNA_AR=0 NCCL_P2P_DISABLE=1 ;;
    *) die "P2P must be 1 or 0 (got '$P2P')" ;;
esac

# PLE offload has to be known before ALLOC_CONF=auto is resolved.
case $ALLOC_CONF in
    false) export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False} ;;
    true) export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True} ;;
    auto)
        if [[ ${VLLM_PLE_CPU_OFFLOAD:-0} == 1 ]]; then
            export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False}
        else
            export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
        fi
        ;;
    "") ;;
    *) die "ALLOC_CONF must be false, true or auto (got '$ALLOC_CONF')" ;;
esac

# --- runtime defaults shared by both modes ---------------------------------
export VLLM_WORKER_MULTIPROC_METHOD=${VLLM_WORKER_MULTIPROC_METHOD:-spawn}
export GPU_MAX_HW_QUEUES=${GPU_MAX_HW_QUEUES:-2}
export VLLM_ROCM_USE_AITER=${VLLM_ROCM_USE_AITER:-0}
export VLLM_ROCM_USE_AITER_MOE=${VLLM_ROCM_USE_AITER_MOE:-0}
export TORCH_BLAS_PREFER_HIPBLASLT=${TORCH_BLAS_PREFER_HIPBLASLT:-0}
export VLLM_BATCH_INVARIANT=${VLLM_BATCH_INVARIANT:-0}
export ROCPROFILER_REGISTER_ENABLED=${ROCPROFILER_REGISTER_ENABLED:-0}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
TPP=$((TP * PP))
hip_explicit=0
if [[ -n ${HIP_VISIBLE_DEVICES:-} || -n ${GPUIDS:-} ]]; then hip_explicit=1; fi
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-${GPUIDS:-0,1,2,3}}
gpu_line="HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-${GPUIDS:-0,1,2,3}}"
tunableop_line="resolved at launch"

# PCI_BUSES -> HIP indices (rank order). Buses survive card/riser moves; a HIP
# index does not. Needs a python with torch on this host, so it runs for both
# modes from $VENV when that exists.
if [[ -n $PCI_BUSES && $hip_explicit == 0 ]]; then
    read -r -a buses <<<"${PCI_BUSES//,/ }"
    ((${#buses[@]} == TPP)) || die "PCI_BUSES lists ${#buses[@]} GPUs but TP*PP is $TPP"
    py=""
    [[ -n ${VENV:-${VIRTUAL_ENV:-}} ]] && py=${VENV:-${VIRTUAL_ENV:-}}/bin/python
    if [[ -n $py && -x $py ]] && resolved=$(
        env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES \
            "$py" - "${buses[@]}" <<'PY'
import sys
import torch
want = [a.lower().split(":")[-1] for a in sys.argv[1:]]
have = {}
for i in range(torch.cuda.device_count()):
    have.setdefault("%02x" % torch.cuda.get_device_properties(i).pci_bus_id, i)
missing = [b for b in want if b not in have]
if missing:
    sys.exit("no GPU on PCI bus %s (present: %s)" % (",".join(missing), " ".join(sorted(have))))
if len(set(want)) != len(want):
    sys.exit("a PCI bus is listed twice: %s" % " ".join(want))
print(",".join(str(have[b]) for b in want))
PY
    ); then
        export HIP_VISIBLE_DEVICES=$resolved
        gpu_line="PCI_BUSES='${buses[*]}' -> HIP_VISIBLE_DEVICES=$resolved"
    elif ((print)); then
        gpu_line="PCI_BUSES='${buses[*]}' (resolved at launch)"
    else
        die "PCI_BUSES='${buses[*]}' did not resolve (no torch in \$VENV); set HIP_VISIBLE_DEVICES explicitly"
    fi
fi

if [[ $mode == bare ]]; then
    source_dir=${VLLM_TREE:-}
    runtime=${VENV:-${VIRTUAL_ENV:-}}
    if ((print)); then
        source_dir=${source_dir:-/path/to/vllm-rdna}
        runtime=${runtime:-/path/to/venv}
    else
        [[ -n $source_dir ]] || die 'VLLM_TREE=/path/to/vllm-rdna is required'
        [[ -d $source_dir ]] || die "VLLM_TREE=$source_dir is not a directory"
        [[ -n $runtime ]] || die 'VENV=/path/to/venv is required (or activate one)'
        [[ -x $runtime/bin/python ]] || die "VENV=$runtime has no bin/python"
    fi
    export VLLM_TREE=$source_dir VENV=$runtime
    ROCM_SDK_ROOT=${ROCM_SDK_ROOT:-/opt/rocm/core-7.14}
    ROCM_SDK_LIB=$runtime/lib/python3.12/site-packages/_rocm_sdk_libraries/lib
    ROCM_SDK=$runtime/lib/python3.12/site-packages/_rocm_sdk_core/lib
    export LD_LIBRARY_PATH="$ROCM_SDK_LIB:$ROCM_SDK:$ROCM_SDK/host-math/lib:$ROCM_SDK/rocm_sysdeps/lib:$ROCM_SDK/core/lib:$runtime/lib/python3.12/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export ROCM_HOME=${ROCM_HOME:-$ROCM_SDK_ROOT} ROCM_PATH=${ROCM_PATH:-$ROCM_SDK_ROOT}
    export HIP_PATH=${HIP_PATH:-$ROCM_SDK_ROOT} HIP_ROOT_DIR=${HIP_ROOT_DIR:-$ROCM_SDK_ROOT}
    export PATH="$ROCM_SDK_ROOT/bin:$PATH"
    export PYTHONPATH="$source_dir${PYTHONPATH:+:$PYTHONPATH}"

    if [[ -n $source_dir && -r $source_dir/tools/rdna2_028/tunableop_env.sh ]]; then
        # shellcheck source=/dev/null
        source "$source_dir/tools/rdna2_028/tunableop_env.sh"
        if [[ ${TUNABLEOP:-1} == 1 ]]; then
            if ((print)); then
                tunableop_line="fork rows under ${TUNABLEOP_ROOT:-$source_dir/tunableop} (auto-selected at launch)"
            else
                TUNABLEOP_RANKS=$TPP configure_tunableop \
                    "$ROCM_SDK_LIB/librocblas.so.5" "${TUNABLEOP_ROOT:-$source_dir/tunableop}" || exit 1
            fi
        else
            export PYTORCH_TUNABLEOP_ENABLED=0 PYTORCH_TUNABLEOP_TUNING=0
            tunableop_line="disabled (TUNABLEOP=0)"
        fi
    else
        if ((print)); then
            tunableop_line="fork helper not found under VLLM_TREE (launch uses auto rows)"
        else
            export PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0
            export PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED=0
            export PYTORCH_TUNABLEOP_FILENAME=${TUNABLEOP_FILE:-$HOME/.cache/tunableop/tunableop_results.csv}
            tunableop_line="per-user rows at $PYTORCH_TUNABLEOP_FILENAME (fork helper not found)"
        fi
    fi
    if [[ $TUNED_CONFIG == 1 ]]; then
        export VLLM_TUNED_CONFIG_FOLDER=${VLLM_TUNED_CONFIG_FOLDER:-$source_dir/tuned-moe}
    fi
    TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$HOME/.cache/vllm-recipes/triton}
    TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/vllm-recipes/inductor}
    TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$HOME/.cache/vllm-recipes/extensions}
    export TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR TORCH_EXTENSIONS_DIR
else
    # The image carries its own runtime paths; never forward the host's.
    unset PYTHONPATH LD_LIBRARY_PATH
    if [[ $TUNED_CONFIG == 1 ]]; then
        export VLLM_TUNED_CONFIG_FOLDER=${VLLM_TUNED_CONFIG_FOLDER:-/src/vllm/tuned-moe}
    fi
    if [[ -n ${TUNABLEOP_DIR:-} ]]; then
        export PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0
        export PYTORCH_TUNABLEOP_FILENAME=$TUNABLEOP_DIR/tunableop_results.csv
        tunableop_line="rows in $TUNABLEOP_DIR (mounted image path)"
    else
        tunableop_line="image default rows (set TUNABLEOP_DIR=... for a named set)"
    fi
fi

# --- attention backend -----------------------------------------------------
attention_backend=""
case $ATTN in
    fa)
        export VLLM_USE_RDNA2_FA=1
        export VLLM_FA_RDNA2_GQA_DECODE=${VLLM_FA_RDNA2_GQA_DECODE:-1}
        unset FLASH_ATTENTION_TRITON_AMD_ENABLE || true
        attention_backend=RDNA_ATTN
        ;;
    triton)
        export VLLM_USE_RDNA2_FA=0
        export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
        attention_backend=TRITON_ATTN
        ;;
    none | off) ;;
    *) die "ATTN must be fa, triton or none (got '$ATTN')" ;;
esac

# --- speculative decoding and capture ladder -------------------------------
declare -a spec_args=()
capture_sizes=${CG_SIZES:-'[1,2,4,8]'}
if [[ $MTP != 0 ]]; then
    spec_extra=""
    case $MTP_DYNAMIC_MODE in
        static)
            [[ -n $MTP_DYNAMIC_SCHEDULE ]] &&
                spec_extra+=",\"num_speculative_tokens_per_batch_size\":$MTP_DYNAMIC_SCHEDULE"
            ;;
        adaptive)
            spec_extra+=",\"num_speculative_tokens_per_batch_size\":[[1,${SEQS:-8},$MTP]]"
            spec_extra+=",\"speculator_options\":{\"adaptive_k\":$MTP_ADAPTIVE_OPTIONS}"
            ;;
        *) die "MTP_DYNAMIC_MODE must be 'static' or 'adaptive' (got '$MTP_DYNAMIC_MODE')" ;;
    esac
    spec_args=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP,\"use_local_argmax_reduction\":true$spec_extra}")
    width=$((MTP + 1))
    sizes=""
    for mult in 1 2 4 8; do sizes="$sizes$((width * mult)),"; done
    capture_sizes=${CG_SIZES:-"[${sizes%,}]"}
fi
if [[ -n ${SPEC_CONFIG:-} ]]; then
    spec_args=(--speculative-config "$SPEC_CONFIG")
fi

# --- compilation -----------------------------------------------------------
if [[ $EAGER == 1 ]]; then
    comp_config=""
elif [[ -n $COMPILATION_CONFIG ]]; then
    comp_config=$COMPILATION_CONFIG
else
    comp_config="{"
    [[ -n $COMPILE_MODE ]] && comp_config+="\"mode\":$COMPILE_MODE,"
    comp_config+="\"cudagraph_mode\":\"$CG_MODE\""
    if [[ -n $CG_PREFILL_SIZES || -n $CG_DECODE_REQ_SIZES ]]; then
        [[ -n $CG_PREFILL_SIZES ]] &&
            comp_config+=",\"prefill_cudagraph_capture_token_sizes\":$CG_PREFILL_SIZES"
        [[ -n $CG_DECODE_REQ_SIZES ]] &&
            comp_config+=",\"decode_cudagraph_capture_request_sizes\":$CG_DECODE_REQ_SIZES"
    elif [[ $CG_CAPTURE_SIZES == 1 ]]; then
        comp_config+=",\"cudagraph_capture_sizes\":$capture_sizes"
    fi
    comp_config+="$CG_EXTRA}"
fi

# --- command ---------------------------------------------------------------
case $SERVE_ENTRY in
    cli) py_args=(-m vllm.entrypoints.cli.main serve) ;;
    api) py_args=(-m vllm.entrypoints.openai.api_server) ;;
    *) die "SERVE_ENTRY must be 'cli' or 'api' (got '$SERVE_ENTRY')" ;;
esac

if [[ $RUST_FRONTEND == 1 ]]; then
    [[ $SERVE_ENTRY == cli ]] || die "RUST_FRONTEND=1 requires SERVE_ENTRY=cli (got '$SERVE_ENTRY')"
    export VLLM_USE_RUST_FRONTEND=1
    if [[ $mode == docker ]]; then
        export VLLM_RUST_FRONTEND_PATH=${VLLM_RUST_FRONTEND_PATH:-/src/vllm/vllm/vllm-rs}
    else
        export VLLM_RUST_FRONTEND_PATH=${VLLM_RUST_FRONTEND_PATH:-${source_dir:-}/vllm/vllm-rs}
    fi
fi

cmd=("${py_args[@]}" --model "$MODEL")
[[ -n $SERVED_NAME ]] && cmd+=(--served-model-name "$SERVED_NAME")
[[ -n $HOST ]] && cmd+=(--host "$HOST")
cmd+=(--port "$PORT")
[[ -n $attention_backend ]] && cmd+=(--attention-backend "$attention_backend")
cmd+=(--tensor-parallel-size "$TP" --dtype float16)
((PP > 1)) && cmd+=(--pipeline-parallel-size "$PP")
[[ -n $PP_PARTITION ]] && export VLLM_PP_LAYER_PARTITION=$PP_PARTITION
[[ -n $BLOCK_SIZE ]] && cmd+=(--block-size "$BLOCK_SIZE")
[[ -n $REPLAYSSM_STATE_DTYPE ]] && cmd+=(--replayssm-state-dtype "$REPLAYSSM_STATE_DTYPE")
[[ -n $MAXLEN ]] && cmd+=(--max-model-len "$MAXLEN")
cmd+=(--max-num-seqs "$SEQS" --max-num-batched-tokens "$MAXBAT")
[[ -n $LPTH ]] && cmd+=(--long-prefill-token-threshold "$LPTH")
[[ -n $PREFILL_INTERVAL ]] && cmd+=(--prefill-schedule-interval "$PREFILL_INTERVAL")
[[ -n $DECODE_STALL_MS ]] && cmd+=(--decode-stall-budget-ms "$DECODE_STALL_MS")
[[ -n $DECODE_SHARE ]] && cmd+=(--decode-time-share "$DECODE_SHARE")
[[ -n $DECODE_STALL_MAX_OVERHEAD ]] && cmd+=(--decode-stall-max-overhead "$DECODE_STALL_MAX_OVERHEAD")
case ${DECODE_STALL_FIT_ALL,,} in
    1 | true) cmd+=(--decode-stall-fit-all) ;;
    0 | false) cmd+=(--no-decode-stall-fit-all) ;;
    "") ;;
    *) die "DECODE_STALL_FIT_ALL must be 1, 0, true, false or empty (got '$DECODE_STALL_FIT_ALL')" ;;
esac
[[ -n $DIST_TIMEOUT ]] && cmd+=(--distributed-timeout-seconds "$DIST_TIMEOUT")
[[ -n $GMEM ]] && cmd+=(--gpu-memory-utilization "$GMEM")
[[ $KV != auto ]] && cmd+=(--kv-cache-memory-bytes "$KV")
if [[ $EAGER == 1 ]]; then
    cmd+=(--enforce-eager)
elif [[ -n $comp_config ]]; then
    cmd+=(--compilation-config "$comp_config")
fi
((${#spec_args[@]})) && cmd+=("${spec_args[@]}")

if [[ $engram_disk == 1 ]]; then
    cmd+=(--engram-config '{"disk_offload":true}')
fi

for feat in $FEATURES; do
    case $feat in
        trust-remote-code) cmd+=(--trust-remote-code) ;;
        prefix-caching)
            if [[ ${ENABLE_PREFIX_CACHING:-1} != 0 ]]; then
                cmd+=(--enable-prefix-caching)
            else
                cmd+=(--no-enable-prefix-caching)
            fi
            ;;
        prompt-tokens-details) cmd+=(--enable-prompt-tokens-details) ;;
        auto-tool) cmd+=(--enable-auto-tool-choice --tool-call-parser qwen3_coder) ;;
        reasoning) cmd+=(--reasoning-parser qwen3) ;;
        expert-parallel) cmd+=(--enable-expert-parallel) ;;
        language-model-only) cmd+=(--language-model-only) ;;
        skip-mm-profiling) cmd+=(--skip-mm-profiling) ;;
        mamba-align) cmd+=(--mamba-cache-mode align) ;;
        vision-cap)
            cmd+=(--limit-mm-per-prompt "$LIMIT_MM_PER_PROMPT")
            cmd+=(--mm-processor-kwargs "$MM_PROCESSOR_KWARGS")
            ;;
        *) die "unknown FEATURES token '$feat' in recipe '$(basename "$recipe_file")'" ;;
    esac
done
if [[ -n ${EXTRA_ARGS:-} ]]; then
    read -r -a extra <<<"$EXTRA_ARGS"
    cmd+=("${extra[@]}")
fi

quote() {
    local s=$1
    s=${s//\'/\'\\\'\'}
    printf "'%s'" "$s"
}

if ((print)); then
    printf '# recipe:    %s\n' "${recipe_file#"$REPO"/}"
    printf '# mode:      %s\n' "$mode"
    printf '# tunableop: %s\n' "$tunableop_line"
    printf '# entry:     %s\n' "$SERVE_ENTRY"
    printf '# ple:       %s%s\n' "$PLE" "${PLE_QUANT_DIR:+ ($PLE_QUANT_DIR)}"
    printf '# gpus:      %s\n' "$gpu_line"
    printf '\n# --- environment ---\n'
    while IFS= read -r name; do
        value=${!name}
        [[ $name == HF_TOKEN ]] && value='<redacted>'
        printf 'export %s=%s\n' "$name" "$(quote "$value")"
    done < <(env_names)
    printf '\n# --- command ---\n'
    if [[ $mode == docker ]]; then
        printf 'docker run --device /dev/kfd --device /dev/dri ... --entrypoint python %s' "$(quote "$IMAGE")"
    else
        printf '%s' "$(quote "$runtime/bin/python")"
    fi
    for arg in "${cmd[@]}"; do printf ' %s' "$(quote "$arg")"; done
    printf '\n'
    exit 0
fi

# --- run -------------------------------------------------------------------
if [[ $mode == bare ]]; then
    run_dir=${RUN_CWD:-$HOME/.cache/vllm-recipes/run}
    mkdir -p "$run_dir"
    cd "$run_dir"
    if [[ -n ${LAUNCH_WRAPPER:-} ]]; then
        # shellcheck disable=SC2086 # a wrapper is a command line, e.g. "rocprofv3 ... --"
        exec $LAUNCH_WRAPPER "$runtime/bin/python" "${cmd[@]}"
    fi
    exec "$runtime/bin/python" "${cmd[@]}"
fi

declare -a docker_args=(
    run --rm
    --device /dev/kfd --device /dev/dri
    --group-add video --group-add render
    --security-opt seccomp=unconfined
    --ipc host --network host
    --shm-size "${SHM_SIZE:-16g}"
    --entrypoint python
)
[[ -d $MODEL ]] && docker_args+=(-v "$MODEL:$MODEL:ro")
if [[ -n ${GGUF_DIR:-} && -d $GGUF_DIR ]]; then
    docker_args+=(-v "$GGUF_DIR:$GGUF_DIR:ro")
fi
if [[ -n $PLE_QUANT_DIR && -d $PLE_QUANT_DIR ]]; then
    docker_args+=(-v "$PLE_QUANT_DIR:$PLE_QUANT_DIR:ro")
fi
if [[ -d ${HF_HOME:-$HOME/.cache/huggingface} ]]; then
    docker_args+=(-v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface")
fi
while IFS= read -r name; do
    docker_args+=(-e "$name=${!name}")
done < <(env_names)
exec docker "${docker_args[@]}" "$IMAGE" "${cmd[@]}"
