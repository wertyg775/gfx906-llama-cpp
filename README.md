# gfx906-llama.cpp

Custom HIP kernels, speculative decoding, and tensor-parallel execution for AMD Vega 20 (`gfx906`) in [llama.cpp](https://github.com/ggml-org/llama.cpp).

Built for 16 GiB Radeon VII and Radeon Pro VII GPUs running Inkling-2-Mini (48 looped MoE passes, 128 experts top-8, 200k vocabulary) with DSpark speculative decoding. Branched from upstream `b12602` (`418fe97b5`) across 75 implementation commits (+15.7k / -366 lines, 68 files).

## Benchmarks

Measured on a Ryzen 7 5800X host (PCIe 3.0) with Radeon VII and Radeon Pro VII (`gfx906`, 16 GiB HBM2 each). Kernels are verified bit-identical or lossless against reference implementations via `test-backend-ops`.

| Setup | Workload | Prefill | Decode | Peak VRAM |
|---|---|---:|---:|---:|
| 1x Radeon VII, Vulkan baseline (`UD-Q8_K_XL`) | `pp64` / `tg16` | 25.3 t/s | 9.3 t/s | 13.3 GiB |
| 1x Radeon VII, HIP + MoE cache (no spec) | chat / 64k needle | -- | 56.9 / 46.3 t/s | -- |
| 1x Radeon VII, HIP + DSpark Q8_0 (`d3`) | chat / 64k needle | 778.7 t/s | 67.7 / 66.7 t/s | 15.6 GiB |
| 1x Radeon VII, HIP + async upload-ahead (6 CPU layers) | `pp2048` (`d=0` / `d=32k`) | 1,039 / 813 t/s | 47.8 / 43.5 t/s | -- |
| 2x gfx906, `-sm layer` + DSpark Q8_0 (`d3`) | chat (greedy) | -- | 72.8 t/s | 15.1 GiB |
| 2x gfx906, `-sm tensor` + DSpark Q8_0 (`d2`, `T=0.7, p=0.95`) | chat (sampled) | -- | 109.7 t/s | 10.6 / 12.0 GiB |
| 2x gfx906, `-sm tensor` + DSpark Q8_0 (`d2`) | chat (greedy) | -- | 115.3 t/s | 10.6 / 12.0 GiB |

Single-GPU 64k needle test (62,252 tokens) passes 3/3 exact. Dual-GPU `-sm tensor` without speculation reaches 87.4 t/s (`tg128`) and 228.4 t/s (`pp4`).

## Engineering Summary

### GCN / `gfx906` HIP Kernels

- Added 8 fused `ggml` operators for Inkling-2 (`CTRL`, `CLIP`, `CONV`, `MIX`, `REL_BIAS`, `SITU`, `PROJ`, `ATTN`) with CPU and CUDA/HIP backends, eliminating hundreds of kernel launches per token.
- Wrote register-blocked GQA prefill attention using `__builtin_amdgcn_fdot2` and `sched_barrier` software pipelining (`T=1024`, Q8_0 KV): 32k prefill 101.1 -> 33.4 ms (3.0x), 256k prefill 820.7 -> 269.9 ms.
- Replaced LDS `y` reads in NVFP4 MoE MMQ with scalar `s_load_dwordx8` from constant address space, reducing LDS from 30.4 to 21.1 KiB/block (3 blocks/CU) and cutting 2048-token MoE GEMM from 18.37 to 10.64 ms.
- Tuned decode and small-`T` kernels for 60-CU wave occupancy: 1-warp-per-row NVFP4 `mmvq` (-25% to -30%), 3-rows/warp `inkling2_proj` and 4-wave x 3-rows/wave BF16 `mmvf`, DPP row-op argmax in `topk_moe` (14.0 -> 9.5 us), load-pinned `conv` (12.8 -> 5.3 us) and `ctrl_down` (22.4 -> 10.9 us), and fused Hadamard FWHT into Q8_0 KV writes.

### Speculative Decoding (DSpark)

- Added Inkling-2 DSpark drafter export (`convert_hf_to_gguf.py --dspark`), probabilistic draft sampling, and MoE cache warming and verify integration.
- Built multi-token (`T=2..4`) verify kernels: expert-deduplicated NVFP4 / Q5_0 / Q4_K `mmvq`, multi-token BF16 projections, and small-`T` split-KV GQA decode attention (2.00x verify ratio).

### Memory Hierarchy and Host Overlap

- Added second-stream host-weight upload-ahead (`GGML_SCHED_UPLOAD_AHEAD`) into a ring buffer backed by registered `mmap` pages (`GGML_CUDA_REGISTER_HOST=1`), integrated with the MoE cache (prefill 761 -> 896 t/s with 12 CPU layers; 1,039 t/s with 6 CPU layers).
- Implemented async host-device split copies in `ggml_backend_sched`, a compute-kernel path for small pinned transfers, per-row 1D D2H DMA on HIP (avoiding slow 2D blit kernels over PCIe x4), and allocation-plan reuse in `ggml-alloc`.

### Multi-GPU Tensor Parallelism and Sampling

- Enabled 2x `gfx906` `-sm tensor` with a single-GPU DSpark drafter via whole-graph + AllReduce HIP Graph capture, split `output.weight` sharing, and zero-copy async meta-to-draft handoff.
- Added device-side `GGML_OP_ARGMAX_VAL` across vocab shards to avoid 2.4 MB strided D2H reads per greedy verify step.
- Sped up exact top-p over the 200k vocabulary from 1,614 to 151 us/row (10.7x) using 16-token block maxima, trimmed sampler cloning to live candidates, and prefetched later verify rows on worker threads.

## Quick Start

Ubuntu's stock `librocblas5` omits `gfx906` math routines. The build and run scripts use a pinned ROCm `gfx906` container (`mixa3607/rocm-gfx906:7.14-complete`) with CMake preset `x64-linux-hip-gfx906-release`.

```bash
# Build llama-cli, llama-server, and llama-bench
scripts/hip-gfx906/build.sh

# Export the Inkling-2 DSpark drafter from a local checkpoint
python convert_hf_to_gguf.py /path/to/Inkling-2-Mini --dspark --outtype bf16 --outfile Inkling-2-Mini-DSpark.gguf

# Single Radeon VII (64k context, Q8_0 KV, DSpark d3)
scripts/hip-gfx906/run.sh llama-server \
  -m "$MODEL" -md "$DRAFT" --spec-type draft-dspark --spec-draft-n-max 3 \
  --jinja -dev ROCm0 -ngl 99 -fit off -c 65536 -fa on -ctk q8_0 -ctv q8_0

# Dual gfx906 (-sm tensor + single-GPU DSpark d2)
HIP_VISIBLE_DEVICES=1,0 scripts/hip-gfx906/run.sh llama-server \
  -m "$MODEL" -md "$DRAFT" --spec-type draft-dspark --spec-draft-n-max 2 \
  --jinja -sm tensor -ngl 99 -fit off -fa on -ctk q8_0 -ctv q8_0
```

For host-offloaded layers inside a ROCm shell, set `GGML_CUDA_REGISTER_HOST=1` and `GGML_SCHED_UPLOAD_AHEAD=1` (or `=<MiB>`) to overlap weight uploads with prefill compute.

## Upstream

Forked from [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT License). For general build flags, server endpoints, and model tooling, see [docs/build.md](docs/build.md) and [tools/server/README.md](tools/server/README.md).
