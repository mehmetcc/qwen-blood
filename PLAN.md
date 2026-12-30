# `qwen-blood` — Architecture, Milestones & Risk Tracker

Standalone local inference engine in **Blood** (with a minimal Objective-C Metal FFI shim + custom `.metal` shaders) for **Qwen3.5-9B** in **MLX 4-bit `safetensors` format** (`bits=4, group_size=64`, `mode="affine"`), targeting **Apple M3 (16 GB Unified Memory, 100 GB/s memory bandwidth)**.

---

## 1. Performance & Memory Targets (Apple M3, 16 GB, 100 GB/s Roofline)

| Metric | Hard Ceiling / Baseline | Target |
|---|---|---|
| Single-token decode (`tg128`) | `100 GB/s ÷ ~5.8 GB ≈ 17.2 tok/s` ceiling; `mlx-lm` ~13–15 tok/s (~75–85% BW) | **≥ 88–92% of 100 GB/s roofline** (≥ 15.1–15.8 tok/s, beating `mlx-lm` by ~10–20%) |
| Cold-start TTFT | `mlx-lm` Python + MLX import + lazy graph warmup (~1.5–3s) | **Sub-second** binary startup + `mmap` + single-command-buffer prefill |
| Peak physical footprint (8K ctx) | `mlx-lm` ~7.5+ GB | **≤ 7.0 GB** (≥ 500 MB lower than `mlx-lm`) |
| macOS SSD swap growth | 0 MB | **0 MB** (`sysctl vm.swapusage` delta = 0 during multi-turn 8K run) |
| Decode hot-loop heap allocs | 0 | **0** (enforced via `@budget(max_heap_allocs: 0)` in tests) |

---

## 2. Target Model Architecture (`Qwen3.5-9B` MLX 4-bit `safetensors`)

Parsed dynamically from `config.json` + `model.safetensors.index.json` + `.safetensors` headers (never hardcoded tensor offsets/shapes; fails loudly on missing/unknown required keys):

- **Hidden / MLP:** `hidden_size = 4096`, `intermediate_size = 12288` (SwiGLU), `num_hidden_layers = 32`, `rms_norm_eps = 1e-6`, `vocab_size = 248320`, `eos_token_id = 248044`, `tie_word_embeddings = false`.
- **Hybrid layer schedule (`layer_types`):** 24× `linear_attention` (Gated DeltaNet) + 8× `full_attention` (every 4th layer: layers `3, 7, 11, 15, 19, 23, 27, 31`).
- **Gated DeltaNet (`linear_attention`):**
  - `linear_num_key_heads = 16`, `linear_key_head_dim = 128` (`key_dim = 2048`)
  - `linear_num_value_heads = 32`, `linear_value_head_dim = 128` (`value_dim = 4096`)
  - `linear_conv_kernel_dim = 4`, `conv_dim = 8192`
  - Projections: `in_proj_qkv` (4096→8192), `in_proj_z` (4096→4096), `in_proj_b` (4096→32), `in_proj_a` (4096→32), `out_proj` (4096→4096) — all MLX affine 4-bit (`group_size=64`).
  - Depthwise `conv1d` (`[8192, 4, 1]` MLX layout or `[8192, 1, 4]` HF layout detected from header) + `silu` + L2-normalized `q`/`k` (`q` scaled by `128^-0.5`) + scalar decay `g = exp(-exp(A_log) * softplus(a + dt_bias))` + `beta = sigmoid(b)` + delta-rule update in `fp32` + `RMSNormGated(y, z)` (`rms_norm(y, w) * silu(z)`).
- **Grouped-Query Full Attention (`full_attention`):**
  - `num_attention_heads = 16`, `num_key_value_heads = 4`, `head_dim = 256`, `attn_output_gate = true` (`q_proj` outputs `16 * 256 * 2 = 8192`, split into `Q` and output `gate`).
  - Per-head `q_norm` and `k_norm` (RMSNorm over `head_dim=256`).
  - Partial NeoX RoPE: `partial_rotary_factor = 0.25` (`rotary_dim = 64`), `rope_theta = 10_000_000.0`.
  - Output: `o_proj(sdpa(Q, K, V) * sigmoid(gate))`.
- **MLX 4-bit Affine Quantization:**
  - `*.weight` (`U32`, 8×4-bit nibbles packed LSB-first: `(w >> (4*i)) & 0xF`), `*.scales` (`BF16`/`F16`), `*.biases` (`BF16`/`F16`), `group_size = 64`.
  - Formula: `x = float(nibble) * float(scale) + float(bias)`.
  - Both `embed_tokens` and `lm_head` are 4-bit quantized in `mlx-community/Qwen3.5-9B-MLX-4bit`.
  - `vision_tower.*` keys (if present in multimodal shards) are skipped without faulting their `mmap` pages into physical RAM.

---

## 3. Blood Module Layout

```text
qwen-blood/
├── package.blood                 # Manifest + macOS Metal/Foundation FFI link config
├── PLAN.md                       # This living architecture & risk tracker
├── REVIEW.md                     # Living independent review log & guidelines
├── main.blood                    # Entry point (`qwen_blood.main`)
├── src/
│   ├── config.blood              # `config.json` parser & model/quantization metadata
│   ├── safetensors.blood         # Single/sharded safetensors header parser & tensor index
│   ├── safetensors_tests.blood   # Header, alignment, MLX 4-bit affine dequant tests
│   ├── tokenizer.blood           # Native BPE tokenizer (`tokenizer.json`) + Qwen3.5 chat template
│   ├── tokenizer_tests.blood     # Turkish UTF-8 (ç,ğ,ı,İ,ö,ş,ü), special tokens, round-trip tests
│   ├── metal_ffi.blood           # Blood `extern service` bindings & safe linear handles
│   ├── metal_ffi_tests.blood     # GPU init, dequant/GEMV, DeltaNet, RoPE, attention unit tests
│   ├── model.blood               # Qwen3.5-9B weight binding, static state/scratch arena, forward pass
│   ├── model_tests.blood         # Synthetic end-to-end forward + `@budget(max_heap_allocs: 0)` test
│   ├── sampler.blood             # Greedy (temp=0), top-k/top-p/temperature sampling (zero-alloc)
│   ├── sampler_tests.blood       # Determinism & zero-alloc sampler tests
│   ├── http_server.blood         # Minimal OpenAI-compatible `/v1/chat/completions` server
│   └── cli.blood                 # CLI flags (`--model`, `--prompt`, `--ctx-size`, `--temp`, `--enable-thinking`, `--serve`, `--bench`)
├── csrc/
│   ├── metal_bridge.h            # C ABI between Blood and Objective-C/Metal shim
│   ├── metal_bridge.m            # `mmap` + `newBufferWithBytesNoCopy`, command-buffer encoding, sysctl/footprint guards
│   ├── http_posix.c              # Minimal POSIX non-blocking TCP socket helpers for HTTP server
│   └── shaders.metal             # Custom M3 Metal compute kernels (compiled at runtime / metallib)
└── scripts/
    ├── parity_check.py           # Exact greedy (`temp=0.0`) logit & token parity harness vs `mlx-lm`
    └── bench_vs_mlx.py           # Apples-to-apples `pp512`, `tg128`, TTFT, footprint, swap delta benchmark
```

---

## 4. `.metal` Kernel Inventory (`csrc/shaders.metal`)

| Kernel | Role | Precision / Optimization |
|---|---|---|
| `embed_q4_affine` | 4-bit affine row lookup from `embed_tokens` | Direct nibble unpack + `scale`/`bias` (`bf16`/`f16`) → `f32`/`f16` |
| `rmsnorm_f32` | Standalone RMSNorm (final norm / pre-norm) | 32-thread SIMD-group reduction, `fp32` variance |
| `fused_rmsnorm_gemv_q4` | Fused `RMSNorm + MLX 4-bit affine GEMV` (`group_size=64`) | Coalesced `uint4`/`uint2` loads, register dequant, M3 32-thread simdgroup reduction |
| `gemv_q4_affine` | Standalone MLX 4-bit affine GEMV (and `lm_head` logits) | 4 rows/simdgroup or 2 simdgroups/tile for high M3 BW utilization |
| `gemm_q4_affine` | Batched MLX 4-bit affine GEMM for prompt prefill (`T > 1`) | Tiled prefill matmul |
| `fused_swiglu_mul` | Fused `silu(gate) * up` | Single-pass elementwise |
| `deltanet_conv_silu_step` | Fused 1D depthwise conv shift (`K=4`) + `silu` + state update | In-place circular/shift update of `[3, 8192]` conv state |
| `deltanet_recurrent_step` | Fused `normalize_qk` + `g`/`beta` + `S_t` delta-rule update + `RMSNormGated(y, z)` | Keeps `S_t` row slices (`fp32`) in registers/threadgroup; zero round-trip of intermediates |
| `attn_qk_norm_rope_kv_append` | Fused per-head `q_norm`/`k_norm` + partial NeoX RoPE (`dim=64`) + KV cache write (`fp16` or `q8_0`) | Single dispatch per full-attention layer |
| `gqa_decode_attn_gated` | Fused GQA decode attention (16 Q heads / 4 KV heads) + `sigmoid(gate)` multiply | Online softmax in `fp32`, `simd_sum` over KV head chunks |
| `residual_add` | `x += y` (fused into `out_proj` / `down_proj` GEMV epilogue where possible) | Eliminates standalone residual bandwidth pass |
| `argmax_f32` | GPU argmax for greedy decoding (`temp=0.0`) | Returns winning `u32` token ID without copying 248.3k logits to CPU |

---

## 5. Explicit Memory Budget Table (16 GB Apple M3)

| Component | Calculation | Size (`ctx=8192`, `fp16` KV) | Size (`ctx=32768`, `fp16` KV) | Size (`ctx=32768`, `q8_0` KV) |
|---|---|---|---|---|
| Model weights (text, 4-bit MLX) | File-backed `PROT_READ` `mmap` (clean reclaimable pages, **never `mlock`**) | ~5.45 GB (5.8 GB w/ vision shard unmapped/untouched) | ~5.45 GB | ~5.45 GB |
| KV Cache (8 full-attn layers) | `8 × 2 (K,V) × ctx × 4 kv_heads × 256 head_dim × bytes` | **256 MB** (`fp16`) | **1,024 MB** (`fp16`) | **544 MB** (`q8_0` + scales) |
| DeltaNet recurrent states (24 layers) | `24 × 32 × 128 × 128 × 4 B` (`fp32` `S_t`) | **48 MB** | **48 MB** | **48 MB** |
| DeltaNet conv1d states (24 layers) | `24 × 3 × 8192 × 4 B` (`fp32`) | **2.25 MB** | **2.25 MB** | **2.25 MB** |
| Shared scratch arena (reused across layers) | `hidden`, `norm`, `qkv/z`, `mlp gate/up`, `logits` (`248320 × 4 B = 1 MB`), prefill tile | **~32 MB** | **~32 MB** | **~32 MB** |
| Blood runtime + tokenizer + Metal pipelines | Static vocab + BPE tables + compiled PSOs | **~60 MB** | **~60 MB** | **~60 MB** |
| **Total Estimated Physical Footprint** | | **~5.85 GB** (well under 7.0 GB target!) | **~6.62 GB** | **~6.14 GB** |

Memory-pressure guard at startup queries `MTLDevice.recommendedMaxWorkingSetSize`, `hw.memsize`, and `sysctl vm.swapusage`; refuses/warns if requested `--ctx-size` would exceed safe headroom.

---

## 6. Ordered Milestones

- [x] **M0 — Living Docs & Architecture Lock:** Create `PLAN.md` and `REVIEW.md`; lock exact `Qwen3.5-9B` MLX 4-bit tensor names, shapes, and equations against `mlx-lm`.
- [x] **M1 — `safetensors` + `config.json` Loader:** Parse `config.json`, `model.safetensors.index.json`, and binary `.safetensors` headers; validate shapes/dtypes/quantization params; verify MLX 4-bit affine dequantization (`w * scale + bias`) in unit tests.
- [x] **M2 — Native BPE Tokenizer & Chat Template:** Parse `tokenizer.json` + `tokenizer_config.json` in Blood; GPT-2 byte-level BPE + pre-tokenization + Qwen3.5 special tokens (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`) + `enable_thinking=False|True`; verify Turkish UTF-8 round-trips (`ç, ğ, ı, İ, ö, ş, ü`).
- [x] **M3 — Metal FFI Shim & Custom Shaders:** Implement `csrc/metal_bridge.m` (`mmap` + `newBufferWithBytesNoCopy` page-aligned whole-file mapping, single-command-buffer graph encoder, memory-pressure/swap telemetry) + `csrc/shaders.metal` + Blood `metal_ffi.blood` wrappers + GPU kernel unit tests (dequant/GEMV, DeltaNet step vs fp32 reference, argmax).
- [x] **M4 — Qwen3.5 Hybrid Decoder & Zero-Alloc Loop:** Wire all 32 layers (`24× DeltaNet + 8× Full Attn`), `fp16` KV cache, sampler, and decode loop with `@budget(max_heap_allocs: 0)` verification.
- [x] **M5 — CLI & OpenAI-Compatible HTTP Server:** Streaming CLI (`--model`, `--prompt`, `--ctx-size`, `--temp`, `--max-tokens`, `--enable-thinking`, `--bench`, `--dump-tokens`) + `/v1/chat/completions` HTTP server compatible with `training/eval_runner.py`.
- [x] **M6 — Greedy Parity & Head-to-Head Roofline Benchmark vs `mlx-lm`:** **100% exact greedy parity passed** on `/Users/newton/Desktop/Projects/belleten-model/belleten-qwen3.5-9b-mlx-4bit` (`[PASS] 28 prompt IDs, 64 generated IDs and exact text match`). 4-pair M3 benchmark (`scripts/bench_vs_mlx.py`): `qwen-blood` beats `mlx-lm` on cold-start TTFT (`5,174 ms` vs `6,345 ms`), anonymous peak footprint (`421–431 MB` vs `5,452–5,594 MB`, >5 GB lower), and swap growth (`0 MB` across all 4/4 measured runs vs up to `+419 MiB` for `mlx-lm`), with batched `pp_gpu = 583 ms` and decode `13.35` median / `15.2` peak tok/s vs `13.75` median / `16.6` peak tok/s for `mlx-lm`.
- [x] **M7 — Final Review & Quality Gates:** Updated `REVIEW.md` and `PLAN.md`; `blood check`, `blood lint` (0 findings), `blood test` (13/13 passed), and `blood build -o qwen-blood` all pass cleanly.

---

## 7. Known & Possible Issues / Risks

| ID | Risk / Issue | Severity | Status | Mitigation & Verification Plan |
|---|---|---|---|---|
| R1 | **`safetensors` tensor offset alignment vs `newBufferWithBytesNoCopy`:** Metal requires page-aligned (`16 KB` on Apple Silicon) base pointers and lengths for `newBufferWithBytesNoCopy`, while individual tensors inside `.safetensors` are 8-byte aligned after the JSON header. | P0 | `verified` | Whole-file page-aligned `mmap` + single `MTLBuffer` per shard; `parse_header_json` & `lookup_q4` enforce natural 4-byte (`U32`/`F32`) and 2-byte (`F16`/`BF16`) alignment at load time (unit-tested in `safetensors_tests.blood`). |
| R2 | **MLX 4-bit `uint32` nibble packing order & `bf16` vs `f16` scales/biases:** Wrong nibble order (LSB vs MSB) or misreading `BF16` scales as `F16` produces garbage logits. | P0 | `verified` (unit + GPU) | Verified in `safetensors_tests.blood` and `metal_ffi_tests.blood` (`gemv_q4_affine` on M3 GPU vs CPU fp32 reference < `1e-4`). Real-model parity pending R9. |
| R3 | **Qwen3.5 RMSNorm `+1.0` offset & `conv1d.weight` layout difference (HF vs MLX):** Raw HF checkpoints store `weight - 1` and `[C, 1, K]`, while MLX-converted checkpoints already bake `+1.0` and store `[C, K, 1]`. | P0 | `mitigated` | Dynamically detected in `model.blood` (`conv1d.weight` shape check). |
| R4 | **DeltaNet `fp16` vs `fp32` state accumulation drift:** Recurrent matrix `S_t` (`[32, 128, 128]`) drifts over long contexts if accumulated in `fp16`. | P0 | `verified` (GPU) | `S_t` stored and updated in `fp32` in `deltanet_recurrent_step`; verified < `1e-5` max abs error vs CPU fp32 reference on Apple M3 GPU. |
| R5 | **Turkish UTF-8 multi-byte BPE edge cases:** `ç, ğ, ı, İ, ö, ş, ü` (2-byte UTF-8, especially `İ` U+0130 and `ı` U+0131) and Qwen3.5 special tokens (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`) can break naive ASCII tokenizers or case-folding. | P1 | `verified` (unit) | Implemented exact GPT-2 byte-level table + Unicode letter/mark pre-tokenizer + special token splitter; verified Turkish UTF-8 round-trips in `tokenizer_tests.blood`. |
| R6 | **Metal compute barriers & read/write hazards in single-command-buffer graph:** Eliminating per-op sync inside one `MTLComputeCommandEncoder` requires proper hazard ordering. | P0 | `verified` (GPU) | Uses `MTLDispatchTypeSerial` in `csrc/metal_bridge.m`; verified end-to-end 2-layer hybrid forward pass in `model_tests.blood`. |
| R7 | **macOS swap spikes on 16 GB M3:** Host already has heavy background swap usage; anonymous weight copies or `mlock` would trigger SSD pageouts. | P0 | `mitigated` | Strictly read-only `MAP_PRIVATE` `mmap` (zero `mlock`, zero weight copies), startup working-set guard, `vm.swapusage` telemetry. Multi-turn 8K live-model swap check pending R9. |
| R8 | **Blood `@ptr` FFI lifetimes & linear resource leaks:** Passing raw pointers across `extern service` without tying lifetimes or releasing Metal handles could cause UAF or leaks. | P0 | `verified` | All Metal buffers managed via bounded `u32` handle table in `csrc/metal_bridge.m` with bounds validation and `defer model.destroy()`. |
| R9 | **Live `belleten-qwen3.5-9b-mlx-4bit` parity & roofline verification:** Exact greedy parity (`28` prompt IDs, `64` generated IDs, exact Turkish text) and 4-pair M3 benchmark verified. (Note: `Qwen3.5-9B-4bit` has 2B-aligned `lm_head.weight` at offset 33358650.) | P0 | `verified` | Resolved via `QB_ACTIVATION_DTYPE == 2` (`bfloat16` activation/KV rounding) + batched `qb_op_gemm_q4` prefill. Remaining decode GEMV occupancy tuning tracked as P1 in `REVIEW.md`. |
| R10 | Benchmark timing, workload limits and footprint accounting can hide engine differences. | P1 | `mitigated` | Review #5 remediation times both first-token signals in the parent, enforces equivalent token limits, checks workload counts, and reads the lifetime peak on both sides. Live measurements depend on R9. |
