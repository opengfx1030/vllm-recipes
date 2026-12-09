# vllm-recipes

Static serve configurations for [opengfx1030/vllm-rdna](https://github.com/opengfx1030/vllm-rdna)
on gfx1030 (Radeon PRO V620). One file per model + quantization + topology.
`serve.sh` turns a recipe into the environment and the exact `vllm serve`
command, bare-metal or in the container image.

Recipes are data, not scripts: a `.env` file is shell `KEY=value` lines, layered
with `source` lines that point at a shared file under `lib/`. A recipe states
only what differs from its layer; `PRINT=1` shows the resolved plan.

## Quick start

Bare-metal (editable vllm-rdna tree + venv):

```bash
VLLM_TREE=/path/to/vllm-rdna VENV=/path/to/venv MODEL=/path/to/ckpt \
  ./serve.sh RECIPE=qwen4exp/Qwen3.8-Flash-Next/awq-w4a16_tp4_mtp2
```

Container image:

```bash
MODEL=/path/to/ckpt \
  ./serve.sh RECIPE=qwen4exp/Qwen3.8-Flash-Next/awq-w4a16_tp4_mtp2 MODE=docker \
  IMAGE=ghcr.io/opengfx1030/vllm-rdna:nightly
```

Dry run — prints environment, GPU mapping and command, launches nothing:

```bash
PRINT=1 MODEL=/path/to/ckpt ./serve.sh RECIPE=awq-w4a16_tp4_mtp2
```

Override any key after the recipe (`PRINT=1` shows the result):

```bash
./serve.sh RECIPE=qwen3.5/Qwen3.8-27B/hi2-3.0bpw_tp2 KV=8589934592 MAXLEN=32768
```

Precedence, lowest to highest: shared layer -> recipe -> caller environment ->
trailing `KEY=value` arguments.

## Layout

```
recipes/<family>/<model>/<quant>_<parallelism>[_<variant>].env
lib/        shared layers (base, rdna, per-model defaults)
serve.sh    loader + launcher (bare and docker)
check.sh    offline validation: every recipe resolves and prints
```

`<family>` is the engine's architecture family, not the vendor or the release:
`qwen3.5` (Qwen3.5/3.6/3.8 dense-hybrid checkpoints), `qwen4exp` (Flash-Next),
`deepseek-v4`, `inkling2`. `<model>` is the exact checkpoint name
(`Qwen3.8-27B`, `Qwen3.8-Flash-Next`, `DeepSeek-V4-Flash`, `Inkling-2-Mini`),
so a Qwen3.5 checkpoint later lands next to the 3.8 one under `qwen3.5/`.

File names: lowercase, `_` separated. `<quant>` is the checkpoint format
(`awq-w4a16`, `awq-int4`, `exl3`, `exl3-3.0bpw`, `hi2-3.0bpw`, `gguf-q4_k_xl`,
`nvfp4-mxfp8`, `k128-fp8-mxfp4`). `<parallelism>` is `tp<N>`, `tp<N>_pp<N>` or
`pp<N>` and is always written. `<variant>` names a non-default decoding mode or
serving profile (`mtp2`, `dspark`, `leapquant`, `breakable`, `agentic`).

## Recipes

| Recipe | Cards | Port | Notes |
| --- | --- | --- | --- |
| `qwen4exp/Qwen3.8-Flash-Next/awq-w4a16_tp4_mtp0` | 4 | 18096 | Flash-Next AWQ, plain decode |
| `qwen4exp/Qwen3.8-Flash-Next/awq-w4a16_tp4_mtp2` | 4 | 18096 | + MTP=2, W4A8 prefill |
| `qwen4exp/Qwen3.8-Flash-Next/awq-w4a16_tp4_mtp0_agentic` | 4 | 18094 | tool/reasoning parsers, 6 seqs, `0.0.0.0` |
| `qwen4exp/Qwen3.8-Flash-Next/awq-w4a16_tp4_mtp2_dflash2` | 4 | 18096 | Inco DFlash2 drafter, `--monokernel` |
| `qwen4exp/Qwen3.8-Flash-Next/awq-w4a16_tp4_mtp2_leapquant` | 4 | 18096 | lossy INT8 GDN state, 512-token blocks |
| `qwen4exp/Qwen3.8-Flash-Next/awq-w4a16_tp1_pp3` | 3 | 18096 | text only, stage 0 carries the PLE table |
| `qwen4exp/Qwen3.8-Flash-Next/awq-w4a16_tp1_pp3_mtp2` | 3 | 18097 | + MTP=2, 4 seqs |
| `qwen4exp/Qwen3.8-Flash-Next/awq-w4a16_tp8_mtp2` | 8 | 18098 | TP8/EP8 across both PCIe switches |
| `qwen4exp/Qwen3.8-Flash-Next/awq-w4a16_tp4_pp2_mtp2` | 8 | 18099 | TP4 x PP2, one stage per slot |
| `qwen4exp/Qwen3.8-Flash-Next/exl3_tp4_mtp0` | 4 | 18094 | Flash-Next EXL3, tool/reasoning parsers |
| `qwen4exp/Qwen3.8-Flash-Next/gguf-q4_k_xl_tp4_mtp0` | 4 | 18096 | needs `GGUF_DIR` |
| `qwen3.5/Qwen3.8-27B/awq-int4_tp4` | 4 | 18210 | dense hybrid GDN, W4A8 prefill |
| `qwen3.5/Qwen3.8-27B/awq-int4_tp2_breakable` | 2 | 18094 | breakable F&P graphs, 16-token blocks |
| `qwen3.5/Qwen3.8-27B/exl3-3.0bpw_tp4` | 4 | 18105 | EXL3 `mul1`, 20K context |
| `qwen3.5/Qwen3.8-27B/hi2-3.0bpw_tp2` | 2 | 18211 | HI2 (`rdna_hint_flex`), throughput |
| `qwen3.5/Qwen3.8-27B/hi2-3.0bpw_tp2_mtp2` | 2 | 18211 | + MTP=2, c <= 4 |
| `deepseek-v4/DeepSeek-V4-Flash/k128-fp8-mxfp4_tp4` | 4 | 18300 | fp8 KV, MXFP4 experts |
| `inkling2/Inkling-2-Mini/nvfp4-mxfp8_tp1` | 1 | 18221 | native HIP path, 180K context |
| `inkling2/Inkling-2-Mini/nvfp4-mxfp8_tp1_dspark` | 1 | 18221 | DSpark, 7 drafted / 2 verified |
| `inkling2/Inkling-2-Mini/nvfp4-mxfp8_tp1_dspark_adaptive` | 1 | 18221 | + adaptive K, 32K-id draft vocab |
| `inkling2/Inkling-2-Mini/nvfp4-mxfp8_tp2` | 2 | 18222 | full 1M context |
| `inkling2/Inkling-2-Mini/nvfp4-mxfp8_tp2_dspark` | 2 | 18222 | DSpark, 780K context |
| `inkling2/Inkling-2-Mini/nvfp4-mxfp8_tp4` | 4 | 18223 | full 1M context, 4096-token chunks |

Bare names are unique, so `RECIPE=awq-w4a16_tp4_mtp2` works as well as the
full path.

## Keys

`serve.sh` consumes these; everything else in a recipe is passed through.

| Key | Meaning |
| --- | --- |
| `MODEL` | checkpoint directory (required) |
| `VLLM_TREE`, `VENV` | bare mode: editable tree and its venv |
| `IMAGE`, `MODE` | docker mode: image tag; `bare` (default) or `docker` |
| `TP`, `PP`, `PP_PARTITION` | tensor/pipeline size and layer split |
| `PCI_BUSES` | hex PCI buses in rank order, resolved to `HIP_VISIBLE_DEVICES` |
| `MTP` / `SPEC_CONFIG` | MTP width (capture ladder follows) or a full `--speculative-config` |
| `ATTN` | `fa` (RDNA_ATTN + GQA decode), `triton`, or `none` |
| `FEATURES` | space-separated flags: `prefix-caching`, `mamba-align`, `language-model-only`, `trust-remote-code`, `expert-parallel`, `vision-cap`, `skip-mm-profiling`, `prompt-tokens-details`, `auto-tool`, `reasoning` |
| `PLE`, `PLE_QUANT_DIR` | n-gram table backend: `bf16` (default), `int4`, `int4-disk`, `exl3` |
| `GGUF_DIR` | GGUF weights directory (GGUF recipe) |
| `KV`, `GMEM` | KV cache bytes (or `auto`) and `--gpu-memory-utilization` |
| `TUNABLEOP`, `TUNABLEOP_PREFER`, `TUNABLEOP_PROFILE` | rocBLAS row selection (bare mode) |

Unrecognised `KEY=value` overrides are exported only if the name starts with a
known prefix (`VLLM_`, `RCCL_`, `NCCL_`, `HSA_`, `HIP_`, `RDNA_`, ...); the rest
are shell variables for the launcher.

## Host notes

- gfx1030 only. FP16 is enforced; there is no BF16 path.
- `PLE=int4` / `int4-disk` need `PLE_QUANT_DIR=<ples_int4 dir>` (a `META.json`
  and the shards). Plain `bf16` keeps the ~95 GB table in host RAM and is why
  the PP3 and TP2 27B recipes exist.
- The eight-card recipes carry the reference box's `PCI_BUSES`; on another host
  pass `PCI_BUSES=...` (rank order) or an explicit `HIP_VISIBLE_DEVICES`.
- Docker mode uses host networking so `PORT` and `--host` behave as in bare
  mode. Only `MODEL`, `GGUF_DIR`, `PLE_QUANT_DIR` and the HF cache are mounted.
  TunableOp uses the image's rows; per-recipe row sets are a bare-mode feature.
- No `/tmp`: caches default to `~/.cache/vllm-recipes`.

Long-form evidence for every switch lives in the fork:
[`docs/rdna/serving.md`](https://github.com/opengfx1030/vllm-rdna/blob/rdna_extras/docs/rdna/serving.md)
and the per-model docs it links.
