# vllm-recipes

Serve configurations for [opengfx1030/vllm-rdna](https://github.com/opengfx1030/vllm-rdna)
on gfx1030 (Radeon PRO V620). One file per model + quantization + topology.
`serve.sh` resolves a recipe into the environment and the exact `vllm serve`
command, bare-metal or in the container image. It mirrors
`rdna_extras@5cc78d5202`: 45 recipes, and every resolved plan matches the fork
launcher (`check.sh` plus `check-upstream.sh`, see [Verification](#verification)).

## Quick start

```bash
# bare: a vllm-rdna checkout and its venv
VLLM_TREE=/path/to/vllm-rdna VENV=/path/to/venv MODEL=/path/to/ckpt \
  ./serve.sh RECIPE=qwen4exp/Qwen3.8-Flash-Next/awq-w4a16_tp4_mtp2

# container image: MODE=docker mounts MODEL and passes only launcher env
MODEL=/path/to/ckpt ./serve.sh RECIPE=qwen3.5/Qwen3.8-27B/hi2-3.0bpw_tp2 \
  MODE=docker IMAGE=ghcr.io/opengfx1030/vllm-rdna:nightly

# show the plan (environment, TunableOp profile, exact argv) and exit
PRINT=1 MODEL=/path/to/ckpt ./serve.sh RECIPE=hy4/Hy4-Flash/hi2-3.5bpw_tp4_rust

# override any key: trailing KEY=value wins; the caller's environment beats the
# recipe; both beat the shared layer defaults
./serve.sh RECIPE=qwen3.5/Qwen3.8-27B/awq-int4_tp4 KV=8589934592 MAXLEN=32768
```

Bare mode needs `VLLM_TREE` (source, for `PYTHONPATH`, `tuned-moe`, TunableOp
rows) and `VENV` (or an activated `$VIRTUAL_ENV`). Docker mode needs only
`MODEL` and, when the checkpoint is a local directory, it is mounted read-only
at the same path. `GGUF_DIR` is mounted too; add `-v` mounts via `DOCKER_ARGS`.

## Layout

```
recipes/<family>/<model>/<quant>_<parallelism>[_<variant>].env
lib/        shared layers (base, rdna, qwen-hybrid, per-family defaults)
serve.sh    loader + launcher (bare and docker)
check.sh    offline gate: every recipe resolves and prints a plan
check-upstream.sh  plan parity against the fork launcher
upstream.map       fork recipe name -> local recipe path
```

`<family>` is the engine's architecture family, not the vendor or the release:
`qwen3.5` (Qwen3.5/3.6/3.8 dense-hybrid checkpoints), `qwen4exp` (Flash-Next
and Qwen4-35B-A3B), `deepseek-v4`, `inkling2`, `hy4`. `<model>` is the exact
checkpoint name (`Qwen3.8-27B`, `Qwen3.8-Flash-Next`, `Qwen4-35B-A3B`,
`Inkling-2-Mini`, `Hy4-Flash`, `DeepSeek-V4-Flash`), so a Qwen3.5 checkpoint
later lands next to the 3.8 one under `qwen3.5/`.

File names are lowercase, `_` separated. `<quant>` is the checkpoint format
(`awq-int4`, `awq-w4a16`, `w4a16-w8a8`, `exl3`, `exl3-3.0bpw`, `hi2-3.0bpw`,
`hi2-3.5bpw`, `hi2-3.51bpw`, `hi2-4.0bpw`, `fitq`, `gguf-q4_k_xl`,
`nvfp4-mxfp8`, `bf16`, `k128-fp8-mxfp4`). `<parallelism>` is `tp<N>`,
`tp<N>_pp<N>` or `pp<N>` and is always written. `<variant>` names a non-default
decoding mode or serving profile (`mtp0`, `mtp2`, `mtp4_adaptive`, `dflash2`,
`dspark`, `rust`, `offload`, `agentic`, `breakable`).

A recipe may build on another with `source "$RD_REPO/<path>"`; the loader
follows the chain, snapshots the caller's overrides, and re-applies them after
the last assignment.

## Recipes

`Cards` is TP x PP. Alternatives of one model share a port on purpose: only one
runs on a given set of cards at a time. `Speculation` is the
`--speculative-config` method.

| Recipe | TP x PP | Cards | Port | Speculation | What |
| --- | --- | --- | --- | --- | --- |
| `deepseek-v4/DeepSeek-V4-Flash/k128-fp8-mxfp4_tp4` | 4x1 | 4 | 18300 | none | fp8 KV, MXFP4 experts, breakable graphs |
| `hy4/Hy4-Flash/hi2-3.5bpw_tp4_rust` | 4x1 | 4 | 18297 | `dfly` N=5 | HI2 3.5 bpw, DFly N=5, zero-Triton, Rust frontend |
| `inkling2/Inkling-2-Mini/hi2-3.51bpw_tp1` | 1x1 | 1 | 18226 | none | HI2 3.51 bpw, 262K, one image/prompt |
| `inkling2/Inkling-2-Mini/hi2-3.51bpw_tp1_dspark` | 1x1 | 1 | 18226 | `dspark` N=7 | HI2, DSpark 7/2, 194K |
| `inkling2/Inkling-2-Mini/hi2-3.51bpw_tp1_rust` | 1x1 | 1 | 18226 | `dspark` N=7 | HI2, DSpark adaptive, Rust frontend |
| `inkling2/Inkling-2-Mini/hi2-3.51bpw_tp2` | 2x1 | 2 | 18227 | `dspark` N=7 | HI2, DSpark 7/2, 760K |
| `inkling2/Inkling-2-Mini/hi2-3.51bpw_tp2_rust` | 2x1 | 2 | 18227 | `dspark` N=7 | HI2, DSpark 7/2, Rust frontend |
| `inkling2/Inkling-2-Mini/hi2-3.51bpw_tp8_rust` | 8x1 | 8 | 18228 | `dspark` N=7 | HI2, DSpark adaptive, 8 cards, Rust |
| `inkling2/Inkling-2-Mini/nvfp4-mxfp8_tp1` | 1x1 | 1 | 18221 | none | NVFP4+MXFP8, 194K, one image/prompt |
| `inkling2/Inkling-2-Mini/nvfp4-mxfp8_tp1_dspark` | 1x1 | 1 | 18221 | `dspark` N=7 | NVFP4, DSpark 7/2 |
| `inkling2/Inkling-2-Mini/nvfp4-mxfp8_tp1_offload` | 1x1 | 1 | 18221 | none | MoE expert offload, fits 16 GiB cards |
| `inkling2/Inkling-2-Mini/nvfp4-mxfp8_tp2` | 2x1 | 2 | 18222 | `dspark` N=7 | NVFP4, DSpark 7/2, 760K |
| `inkling2/Inkling-2-Mini/nvfp4-mxfp8_tp4` | 4x1 | 4 | 18223 | `dspark` N=7 | NVFP4, DSpark 7/2, 1M context |
| `qwen3.5/Qwen3.8-27B/awq-int4_tp1_rust` | 1x1 | 1 | 18210 | `mtp` N=2 | TP=1, MTP2, INT4 KV, Rust frontend |
| `qwen3.5/Qwen3.8-27B/awq-int4_tp2_breakable` | 2x1 | 2 | 18094 | none | breakable graphs, 16-token blocks |
| `qwen3.5/Qwen3.8-27B/awq-int4_tp2_rust` | 2x1 | 2 | 18210 | `mtp` N=2 | TP=2 W8A8, MTP2, INT4 KV, Rust |
| `qwen3.5/Qwen3.8-27B/awq-int4_tp2_w4a16` | 2x1 | 2 | 18210 | none | TP=2 W4A16, 1 MiB one-shot AR |
| `qwen3.5/Qwen3.8-27B/awq-int4_tp2_w4a8` | 2x1 | 2 | 18210 | none | TP=2 selective W4A8 prefill |
| `qwen3.5/Qwen3.8-27B/awq-int4_tp2_w8a8` | 2x1 | 2 | 18210 | none | TP=2 W8A8 prefill, 128K |
| `qwen3.5/Qwen3.8-27B/awq-int4_tp4` | 4x1 | 4 | 18210 | none | W4A16, W4A8 prefill, 1 MiB AR |
| `qwen3.5/Qwen3.8-27B/exl3-3.0bpw_tp4` | 4x1 | 4 | 18105 | none | EXL3 mul1, 20K context |
| `qwen3.5/Qwen3.8-27B/hi2-3.0bpw_tp1_rust` | 1x1 | 1 | 18211 | `mtp` N=2 | TP=1, MTP2, INT4 KV, Rust frontend |
| `qwen3.5/Qwen3.8-27B/hi2-3.0bpw_tp2` | 2x1 | 2 | 18211 | none | HI2, throughput |
| `qwen3.5/Qwen3.8-27B/hi2-3.0bpw_tp2_mtp2` | 2x1 | 2 | 18211 | `mtp` N=2 | HI2 + MTP2, c<=4 |
| `qwen4exp/Qwen3.8-Flash-Next/awq-w4a16_tp1_pp3` | 1x3 | 3 | 18096 | none | 3 cards, text only, PLE on stage 0 |
| `qwen4exp/Qwen3.8-Flash-Next/awq-w4a16_tp1_pp3_mtp2` | 1x3 | 3 | 18097 | `mtp` N=2 | PP3 + MTP2, 4 seqs |
| `qwen4exp/Qwen3.8-Flash-Next/awq-w4a16_tp4_mtp0` | 4x1 | 4 | 18096 | none | plain decode |
| `qwen4exp/Qwen3.8-Flash-Next/awq-w4a16_tp4_mtp0_agentic` | 4x1 | 4 | 18094 | none | tool/reasoning parsers, 6 seqs |
| `qwen4exp/Qwen3.8-Flash-Next/awq-w4a16_tp4_mtp2` | 4x1 | 4 | 18096 | `mtp` N=2 | MTP2, W4A8 prefill |
| `qwen4exp/Qwen3.8-Flash-Next/awq-w4a16_tp4_mtp2_dflash2` | 4x1 | 4 | 18096 | `dflash` N=3 | Inco DFlash2 drafter, monokernel |
| `qwen4exp/Qwen3.8-Flash-Next/awq-w4a16_tp4_mtp2_leapquant` | 4x1 | 4 | 18096 | `mtp` N=2 | INT8 GDN state, 512-token blocks |
| `qwen4exp/Qwen3.8-Flash-Next/awq-w4a16_tp4_pp2_mtp2` | 4x2 | 8 | 18099 | `mtp` N=2 | TP4 x PP2, long context |
| `qwen4exp/Qwen3.8-Flash-Next/awq-w4a16_tp8_mtp2` | 8x1 | 8 | 18098 | `mtp` N=2 | TP8/EP8, both PCIe switches |
| `qwen4exp/Qwen3.8-Flash-Next/exl3_tp4_mtp0` | 4x1 | 4 | 18094 | none | EXL3, agentic parsers |
| `qwen4exp/Qwen3.8-Flash-Next/fitq_tp4_mtp0` | 4x1 | 4 | 18096 | none | FITQ 3.9 bpw, UVA int8 PLE |
| `qwen4exp/Qwen3.8-Flash-Next/fitq_tp4_mtp2_dflash2` | 4x1 | 4 | 18096 | `dflash` N=3 | FITQ + DFlash2 drafter |
| `qwen4exp/Qwen3.8-Flash-Next/gguf-q4_k_xl_tp4_mtp0` | 4x1 | 4 | 18096 | none | GGUF plugin, 32K, text only |
| `qwen4exp/Qwen3.8-Flash-Next/w4a16-w8a8_tp2_offload_rust` | 2x1 | 2 | 18766 | `mtp` N=2 | TP2, expert offload, Rust |
| `qwen4exp/Qwen3.8-Flash-Next/w4a16-w8a8_tp4_mtp2` | 4x1 | 4 | 18096 | `mtp` N=2 | INT8 W8A8 prefill, MTP2 |
| `qwen4exp/Qwen3.8-Flash-Next/w4a16-w8a8_tp4_mtp4_adaptive` | 4x1 | 4 | 18096 | `mtp` N=4 | MTP4 adaptive K, split CG |
| `qwen4exp/Qwen3.8-Flash-Next/w4a16-w8a8_tp4_rust` | 4x1 | 4 | 18097 | `mtp` N=2 | INT8 KV, Rust frontend |
| `qwen4exp/Qwen4-35B-A3B/bf16_tp4_mtp0` | 4x1 | 4 | 18120 | none | BF16->FP16, EP4, vision |
| `qwen4exp/Qwen4-35B-A3B/bf16_tp4_mtp2` | 4x1 | 4 | 18120 | `mtp` N=2 | BF16->FP16, MTP2, vision |
| `qwen4exp/Qwen4-35B-A3B/hi2-4.0bpw_tp1` | 1x1 | 1 | 18120 | `mtp` N=2 | HI2 ~4 bpw, one card, vision |
| `qwen4exp/Qwen4-35B-A3B/hi2-4.0bpw_tp2` | 2x1 | 2 | 18120 | `mtp` N=2 | HI2 ~4 bpw, TP2/EP2, vision |

## Keys

Serving keys (all optional except `MODEL`; defaults are the fork's):

| Key | Meaning |
| --- | --- |
| `SERVE_ENTRY` | `cli` (`vllm ... serve`, required by `RUST_FRONTEND=1`) or `api` |
| `TP`, `PP`, `PP_PARTITION` | tensor/pipeline parallelism, layers per stage |
| `PORT`, `HOST`, `SERVED_NAME` | HTTP surface |
| `MAXLEN`, `SEQS`, `MAXBAT`, `BLOCK_SIZE`, `LPTH`, `PREFILL_INTERVAL` | context, sequences, per-step token budget, block size, long-prefill threshold, prefill cadence |
| `KV`, `GMEM` | `KV=<bytes>` or `KV=auto` with `GMEM=<fraction>` |
| `MTP`, `SPEC_CONFIG` | MTP width, or a full speculative-config JSON (dflash/dfly/dspark) |
| `MTP_DYNAMIC_MODE`, `MTP_DYNAMIC_SCHEDULE`, `MTP_ADAPTIVE_OPTIONS` | `static` schedule or `adaptive` per-batch K |
| `CG_MODE`, `COMPILE_MODE`, `CG_CAPTURE_SIZES`, `CG_PREFILL_SIZES`, `CG_DECODE_REQ_SIZES`, `CG_EXTRA`, `COMPILATION_CONFIG`, `EAGER` | compilation and capture ladder (split sizes win when set) |
| `ATTN` | `fa` (RDNA_ATTN), `triton`, or `none` |
| `FEATURES` | space-separated: `prefix-caching`, `mamba-align`, `expert-parallel`, `vision-cap`, `language-model-only`, `skip-mm-profiling`, `trust-remote-code`, `auto-tool`, `reasoning`, `prompt-tokens-details` |
| `EXTRA_ARGS` | raw extra argv (split on whitespace) |
| `PLE`, `PLE_QUANT_DIR` | `bf16`, `int4`, `int4-disk`, `exl3`, `hi2-disk`, `engram-disk` |
| `TUNED_CONFIG` | export `VLLM_TUNED_CONFIG_FOLDER` (`<tree>/tuned-moe`, image `/src/vllm/tuned-moe`) |
| `TUNABLEOP`, `TUNABLEOP_PREFER`, `TUNABLEOP_PROFILE`, `TUNABLEOP_ROOT` | row-set selection (bare mode) |
| `W4A8`, `RDNA_AR`, `P2P`, `ALLOC_CONF` | aliases: W4A8 sdot4, rdna_ar on/off, P2P off (`NCCL_P2P_DISABLE=1`), allocator mode |
| `RUST_FRONTEND` | `1` = native Rust OpenAI/tokenizer frontend (`SERVE_ENTRY=cli` only) |
| `DECODE_STALL_MS`, `DECODE_SHARE`, `DECODE_STALL_MAX_OVERHEAD`, `DECODE_STALL_FIT_ALL` | decode-stall budget CLI args (legacy `VLLM_RDNA_DECODE_STALL_MS` accepted) |

`MAXBAT` left empty is derived from the KV/SSM block: 2048 (FP16 KV), 4096
(packed KV + FP16 SSM), 6144 (`int4_fp16_block` with the model's FP32 SSM), so
two requests still prefill per step.

Any recipe assignment whose name starts with `VLLM_`, `NCCL_`, `RCCL_`,
`HSA_`, `TORCH_`, `PYTORCH_`, `OMP_`, `PYTHON`, `TOKENIZERS_`, `FLASH_`, `HIP_`,
`ROCM_`, `RDNA_`, `GPU_`, `TRITON_`, `HF_`, `TRANSFORMERS_`, `TUNABLEOP` is
exported to the server. The plan prints only recipe keys plus launcher-set
variables; an unrelated caller environment is never forwarded.

## Devices and host notes

- `HIP_VISIBLE_DEVICES=<list>` picks cards, `GPUIDS=<list>` is its recipe-level
  form. `PCI_BUSES="d1 d4 ..."` (PCI bus numbers, rank order) is resolved to HIP
  indices at launch, so recipes survive card/riser moves; an explicit device
  list wins. The TP8/TP4xPP2 recipes carry the eight-card reference box buses.
- bf16 is not a serving dtype on gfx1030; `--dtype float16` is always passed.
- PLE: Flash-Next/Qwen4 ship a BF16 n-gram table (~95 GB host RAM). `int4`
  needs `PLE_QUANT_DIR` (a `ples_int4` dir with `META.json`); `int4-disk` serves
  the same table through the CPU sidecar; `hi2-disk` and `exl3` mmap the table
  shipped with the checkpoint; `engram-disk` adds `--engram-config`.
- TunableOp rows are rocBLAS-build specific. Bare mode uses the fork's
  hash-matched profile (`TUNABLEOP_PREFER`), docker uses the image rows, or
  `TUNABLEOP_DIR=<profile dir>` for a mounted set.
- `RUST_FRONTEND=1` needs the image/checkout built with `vllm/vllm-rs`.
- Docker mode runs `--network host` with `/dev/kfd`, `/dev/dri`, video/render
  groups, seccomp unconfined and a 16 GiB shm. `DOCKER_ARGS` is appended.

## Verification

```bash
./check.sh            # every recipe resolves, both modes; precedence and isolation
./check-upstream.sh   # same plan through the fork launcher: argv and env
```

`check.sh` needs no GPU, venv, or checkpoint (`PRINT=1`). `check-upstream.sh`
fetches `rdna_extras` (or `--tree /path/to/vllm-rdna`) and fails on plan drift,
an upstream recipe with no local counterpart, or a stale `upstream.map` entry.
At `5cc78d5202` (checked 2026-12-11) all 45 match: identical argv and identical
recipe-set environment. The only intentional deltas are
`VLLM_USE_AOT_COMPILE=0` and `VLLM_DISABLE_COMPILE_CACHE=1` on the recipes
whose fork file leaves them at the engine default. The commits since
`17e592351d` touch only CI/build files; no recipe or launcher line changed.

For measured numbers and the reasoning behind each switch, see the fork's
[`docs/rdna/serving.md`](https://github.com/opengfx1030/vllm-rdna/blob/rdna_extras/docs/rdna/serving.md)
and the per-model docs it links.
