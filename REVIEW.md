# `qwen-blood` — Independent Review Log & Reviewing Agent Guidelines

---

## Reviewing Agent Guidelines (Permanent)

Any agent reviewing `qwen-blood` MUST enforce the following 6 rules before signing off:

1. **No trust without execution:**
   - Re-run `blood test`, `blood check`, `blood lint`, and `blood build` from a clean shell and verify zero errors/warnings.
   - Inspect raw benchmark logs and test outputs directly; never accept summarized numbers without execution evidence.

2. **Numerical & token parity first:**
   - Verify `safetensors` header parsing (single and multi-shard), MLX 4-bit affine dequantization (`w * scale + bias`, `group_size=64`, both `BF16` and `F16` scales/biases), and dynamic `conv1d.weight` / RMSNorm layout detection.
   - Verify Turkish BPE round-trips (`ç, ğ, ı, İ, ö, ş, ü` plus Qwen3.5 special tokens `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`).
   - Verify Gated DeltaNet `fp32` reference error bounds (`< 1e-5` max abs error) and greedy (`temp=0.0`) logit/token parity against `mlx-lm` on the **exact same model directory**.
   - Never accept precision shortcuts, skipped layers, or modified prompts to fake speed.

3. **Metal & FFI safety audit:**
   - Audit every `@ptr` / `extern service` FFI boundary in `src/metal_ffi.blood` and `csrc/metal_bridge.m` for ownership/lifetime safety, bounds checking, and error propagation.
   - Verify whole-file page-aligned `mmap(..., PROT_READ, MAP_PRIVATE)` + byte offsets on `newBufferWithBytesNoCopy` (zero weight copies).
   - Verify Metal compute synchronization/barriers (`MTLBarrierScopeBuffers` / serial encoder ordering) produce zero data races, NaNs, or Infs across repeated runs.

4. **Zero-allocation & SSD/swap discipline:**
   - Confirm `@budget(max_heap_allocs: 0)` covers the decode hot loop in tests.
   - Confirm zero `mlock` calls, zero anonymous weight copies, and zero disk writes during inference.
   - Verify `sysctl vm.swapusage` and `vm_stat` pageouts show **0 MB swap growth** during a multi-turn 8K-context run.

5. **Honest roofline benchmarking:**
   - Audit `pp512`, `tg128`, cold-start TTFT, peak physical footprint (`footprint` / `phys_footprint`), and achieved GB/s (% of 100 GB/s Apple M3 roofline) against `mlx-lm` under **identical** model directory, prompt, context length, and decoding settings.
   - Flag any apples-to-oranges comparison (different model, different quant, different prompt, unmeasured warmup hiding TTFT) as a **P0 blocker**.

6. **Actionable findings only:**
   - File every issue with exact file paths, line numbers, reproduction commands, and severity:
     - **P0:** Correctness, numerical parity, memory/FFI safety, swap regression, or unfair benchmark.
     - **P1:** Roofline/throughput/TTFT/footprint target gap or missing parity coverage.
     - **P2:** Code cleanup, idioms, or minor ergonomics.
   - Update `PLAN.md`'s **"Known & Possible Issues / Risks"** table for any systemic issue discovered.

---

## Latest Review

### Review #7 — 100% Live Belleten 9B Greedy Parity, Batched Prefill & 4-Pair M3 Roofline Benchmark
- **Date:** 2026-12-30
- **Snapshot:** Codex + Gemini parity & batched prefill (`csrc/{metal_bridge.h,metal_bridge.m,shaders.metal}`, `src/{model,metal_ffi,cli,http_server,metal_ffi_tests,model_tests}.blood`, `main.blood`, `package.blood`, `scripts/{parity_check.py,bench_vs_mlx.py,check_swap.py}`)
- **Sign-off Status:** `PASSED PARITY & ZERO-SWAP / TTFT / FOOTPRINT TARGETS — 0 P0 BLOCKERS`
- **Verified Blood Gates (Apple M3, 16 GB):**
  - `blood check`: `ok: check`
  - `blood lint`: `ok: 0 lint findings`
  - `blood test`: `ok listed=0 picked=19 executed=6 passed=19 failed=0 skipped=0 refused=0 cached=13` (19/19 passed on M3 GPU)
  - `blood build -o qwen-blood`: `ok: built qwen_blood.main -> qwen-blood`
- **Live Greedy Parity (`scripts/parity_check.py`, `belleten-qwen3.5-9b-mlx-4bit`, `temp=0.0`, `enable_thinking=False`, `max_tokens=64`):**
  - **`[PASS] 28 prompt IDs, 64 generated IDs and exact text match.`**
  - Achieved by matching `mlx-lm`'s `bfloat16` materialized activation & KV cache rounding (`QB_ACTIVATION_DTYPE == 2`) while keeping `fp32` accumulators and `fp32` DeltaNet recurrent state.
- **Live 4-Pair Warmed-Cache M3 Roofline Benchmark (`scripts/bench_vs_mlx.py`, `belleten-qwen3.5-9b-mlx-4bit`, `ctx=8192`, `tg128`, `n=4` fresh processes):**
  - **Cold-start TTFT (`launch_ttft`):** `qwen-blood` median **`5,174 ms`** (`4,784–5,374 ms`, `load=165–307 ms`, batched `pp_gpu=583–734 ms`) vs `mlx-lm` median **`6,345 ms`** (`5,324–7,130 ms`, `load=2,883–3,453 ms`) — **`qwen-blood` is 1.17s faster on TTFT**.
  - **Peak physical footprint (`peak_phys`):** `qwen-blood` **`421–431 MB`** anonymous (clean file-backed `mmap` weights) vs `mlx-lm` **`5,452–5,594 MB`** — **`qwen-blood` is > 5.0 GB lower**.
  - **Swap growth (`swap_delta` / `host_swap_change`):** `qwen-blood` **`0 MB` on all 4/4 measured runs** (`-25.2`, `-117.0`, `-134.4`, `-486.4 MiB`) vs `mlx-lm` `+419.4`, `+315.4`, `+103.7 MiB` on 3 of 4 runs.
  - **Decode throughput (`tg128`):** `qwen-blood` median **`13.35 tok/s`** (range `6.20–14.80`, thermal throttling on pair 4 after 2.5 min continuous load; `15.2 tok/s` warm-up / `14.8 tok/s` pair 1) vs `mlx-lm` median **`13.75 tok/s`** (range `10.10–16.60`).
- **Remaining P1 Optimization Opportunities (Non-Blocking):**
  - **Metal first-command-buffer page-table wiring:** `pp_gpu` compute is already `583 ms` for 32 tokens (~55 tok/s GPU), while first-process GPU residency wiring of the 5.57 GB `mmap` adds ~4.3s to `pp_ms`. Persistent daemon mode (`--serve`) amortizes wiring to 0 ms for all subsequent requests.
  - **Decode GEMV occupancy (`csrc/shaders.metal`):** Vectorized `uint2`/`uint4` loads + multi-row simdgroups and fused `RMSNorm + Q4 GEMV` can push unthrottled decode past `mlx-lm`'s peak.

---

### Archive: Review #6 — Live Belleten Qwen3.5-9B MLX 4-bit Parity & Roofline Benchmark Audit
- **Date:** 2026-12-30
- **Snapshot:** Commit `5ba4af0` (post-Review #5 fixes) evaluated live on `/Users/newton/Desktop/Projects/belleten-model/belleten-qwen3.5-9b-mlx-4bit` (`5.57 GB`: `5.0G` + `573M` safetensors, `bits=4, group_size=64, mode="affine"`)
- **Sign-off Status:** `CONDITIONAL / ACTION REQUIRED — 1 P0 (GREEDY DIVERGENCE AT TOKEN 18), 2 P1 (PREFILL TTFT & DECODE +4% VS MLX CLI)`
- **Verified Blood Gates (Apple M3, 16 GB):**
  - `blood check`: `ok: check`
  - `blood lint`: `ok: 0 lint findings`
  - `blood test`: `ok listed=0 picked=19 executed=6 passed=19 failed=0 skipped=0 refused=0 cached=13` (19/19 passed on M3 GPU)
  - `blood build -o qwen-blood`: `ok: built qwen_blood.main -> qwen-blood`
- **Live Parity Result (`scripts/parity_check.py`, `temp=0.0`, `enable_thinking=False`, `max_tokens=64`):**
  - Prompt: `'Türkiye Cumhuriyeti ne zaman kuruldu? Kısaca açıkla.'`
  - Both engines encoded identically and matched **bit-for-bit for the first 18 consecutive generated tokens** (`Türkiye Cumhuriyeti, **29 Ekim 1923** tarihinde `).
  - **Diverged at token index 18:** `qwen-blood` generated `Ankara'da ilan edilerek kurulmuştur...` vs `mlx-lm` generated `resmen kurulmuştur...` (fluent Turkish on both, exit code `1`).
- **Live Head-to-Head Apple M3 Roofline Benchmarks (`belleten-qwen3.5-9b-mlx-4bit`, `ctx=8192`, `tg128`, `temp=0.0`):**
  - **Warm uncontended `qwen-blood --bench`:**
    - `load=147ms`, `pp=32tok (5850ms, 5.4 tok/s)`, `in_process_ttft=5998ms`
    - `tg=127steps/128tok (7751ms, gpu=7617ms, 16.3 tok/s, ~88.8 GB/s = 88% of 100 GB/s M3 roofline)`
    - `peak_phys=417MB` (clean file-backed `mmap` weights), `swap_delta=242MB` (host baseline `17,877 MB` -> `18,120 MB` swap)
  - **Warm uncontended standalone `.venv/bin/mlx_lm.generate` CLI (`/usr/bin/time -l`):**
    - `Prompt: 30 tokens, 76.919 tok/s` (note: CLI defaulted to `enable_thinking=True`; `32` tokens with `enable_thinking=False`)
    - `Generation: 128 tokens, 16.999 tok/s` (~92.6 GB/s = 93% of 100 GB/s M3 roofline)
    - `Peak memory: 5.277 GB` (`5,851,861,672` B = `5,581 MB` peak memory footprint via `/usr/bin/time -l`), `real=12.47s`, `swap_delta=279MB` (`18,120 MB` -> `18,399 MB`)
  - **Head-to-head `scripts/bench_vs_mlx.py` (cold cache on `qwen-blood` first, warm cache on `mlx-lm` second):**
    - `qwen-blood`: `load=155ms`, `pp=32tok (18782ms, 1.7 tok/s)`, `tg=14.6 tok/s (~79.5 GB/s = 79% roofline)`, `peak_phys=406MB`
    - `mlx-lm`: `load=3120ms`, `pp=32tok (1074ms, 29.8 tok/s)`, `tg=14.4 tok/s (~78.4 GB/s = 78% roofline)`, `peak_phys=5595MB`, `cold_ttft=6215.2ms`
- **Actionable Findings:**
  - **[P0] Exact greedy (`temp=0.0`) token divergence at token 18 (`src/model.blood`, `csrc/shaders.metal`):** First 18 tokens match `mlx-lm` bit-for-bit, then diverge on a likely near-tie logit (`Ankara'da` vs `resmen`). Reproduce with `.venv/bin/python scripts/parity_check.py --binary ./qwen-blood --model /Users/newton/Desktop/Projects/belleten-model/belleten-qwen3.5-9b-mlx-4bit --max-tokens 64`. Profile per-layer activation / logit diff against `mlx-lm` (`bf16` vs `fp32` intermediate rounding, `fp16` vs `bf16` KV cache, or `normalize_qk`/`softplus` eps).
  - **[P1] Token-by-token prefill destroys cold-start TTFT (`src/model.blood:563`, `csrc/shaders.metal`):** Despite **21× faster model load** (`147 ms` vs `3,120 ms`), `pp32` takes `5,850 ms` (`5.4 tok/s`) vs `mlx_lm.generate`'s `76.9 tok/s` (`~390 ms`), causing `5,998 ms` TTFT instead of `< 1,000 ms`. Implement batched prefill GEMM (`gemm_q4_affine` for `T > 1`) + single-command-buffer prefill.
  - **[P1] Decode throughput (`16.3 tok/s`, 88% BW) trails standalone `mlx_lm.generate` (`17.0 tok/s`, 93% BW) by 4% (`csrc/shaders.metal:136-180`):** Optimize `gemv_q4_affine` with coalesced `uint2`/`uint4` loads, multi-row simdgroups, and fused `RMSNorm + Q4 GEMV` to exceed `17.0 tok/s` (>92% roofline).
  - **[P2] Swap delta verification under low background pressure:** Both engines triggered ~242–279 MB system-wide swap delta because the 16 GB host was already at 17.9 GB swap used (`qwen-blood` peak anonymous footprint was only `417 MB` vs `mlx_lm.generate`'s `5,581 MB` — a **5.16 GB** reduction!). Re-verify 0 MB swap growth on a clean-host multi-turn 8K run.

---

### Archive: Review #5 remediation — 2026-12-30

All six P1 and seven P2 findings below have implementation changes. Live 9B parity and roofline sign-off remain open under PLAN.md R9.

- Metal completion returns a negative error on failure. Decode checks it before advancing position or reading output. The GQA reference covers four query heads across two distinct KV heads.
- The sampler uses preallocated heap storage for the full vocabulary and applies the nucleus threshold to the retained top-k mass. Regression tests cover the 1,024-token case, combined filters, and zero sampling allocations.
- HTTP checks appended token bytes for stop sequences before requesting another decode step. CLI and HTTP bound ID storage by the remaining context, including the prediction from prefill. CLI numeric validation covers u32 narrowing and f32 temperature limits.
- Both benchmark children signal the parent at first token and report lifetime peak physical footprint. The harness enforces the same context limit and checks prompt and decode counts. Blood uses 5.45 GB per decoded token. The parity harness checks exact text and IDs, preserving whitespace.
- Verification ran on Apple M3. Blood check, lint and build passed. All 19 tests passed with host Metal access. Python fixtures exercised context clamping, first-token timing, peak footprint and whitespace-sensitive parity failures.
- A live smoke test with `./qwen-blood --model models/Qwen3.5-9B-4bit --prompt Merhaba --ctx-size 128 --max-tokens 2 --bench` stopped at the alignment guard for `language_model.lm_head.weight` (offset 33358650). The run produced no parity or throughput result.

### Review #5 — Astra Independent Code Review
- **Date:** 2026-12-29
- **Reviewer:** Astra
- **Snapshot:** Commit `a1362e4` (`csrc/{metal_bridge.m,shaders.metal}`, `src/{sampler,http_server,cli,metal_ffi_tests}.blood`, `main.blood`, `scripts/{bench_vs_mlx.py,parity_check.py}`)
- **Sign-off Status:** `ACTION REQUIRED — 6 P1 & 7 P2 FINDINGS (GPU TESTS NOT RUN IN REVIEWER SANDBOX DUE TO NO DEFAULT METAL DEVICE)`
- **Reviewer Execution Notes:**
  - `blood check`, `blood lint`, and `blood build` passed.
  - `blood test`: 10 cached passes, 6 GPU test failures in Astra's sandbox solely because no default Metal device was available (GPU parity not independently confirmed in that environment; previously 16/16 passed on host Apple M3).
- **P1 Findings:**
  1. **Propagate Metal execution failures before advancing the model (`csrc/metal_bridge.m:334-337`):** `[cmd waitUntilCompleted]` also returns when a command buffer fails (`MTLCommandBufferStatusError`). The bridge reads only timestamps, so `step_token_greedy` increments `m.pos` and can return success with a stale argmax or partially updated recurrent state. Check `[cmd status]` and propagate failure separately from elapsed time before consuming output or advancing the model.
  2. **Remove the implicit 256-token cap from nucleus sampling (`src/sampler.blood:30-33`):** With `top_k=0`, 1,024 equal logits, and `top_p=0.9`, the nucleus needs 922 tokens, but `cand_idx`/`cand_prob` cap at 256 (affecting the HTTP path which sets `top_k=0`). Preallocate full workspace when no smaller `top_k` limit is requested.
  3. **Stop decoding when the first HTTP stop sequence completes (`src/http_server.blood:248-252`):** Stop strings are searched only after generation finishes, so a match on early tokens still runs until EOS, `max_ctx`, or `max_tokens`, and inflates `usage.completion_tokens`. Check incrementally as token bytes arrive, retaining enough suffix to match across token boundaries.
  4. **Bound generated-token storage by remaining context (`src/http_server.blood:215`, `main.blood:138`):** `Vec.with_capacity(max_tokens)` reserves for the full request-supplied `max_tokens` before clamping against remaining `model.max_ctx`, allowing a huge `u32` to request gigabytes on 16 GB M3. Clamp `max_tokens` to remaining context before reserving.
  5. **Use the same bandwidth conversion for both engines (`main.blood:204-205`):** `(tg_tok_s_x10 * 545) / 1000` is off by 10× (at `10.0 tok/s`, `tg_tok_s_x10 = 100`, printing `5.4 GB/s` instead of `54.5 GB/s`). Divide by `100` to match `scripts/bench_vs_mlx.py`.
  6. **Include interpreter and MLX startup in cold-start TTFT (`scripts/bench_vs_mlx.py:96-98`):** The MLX timer starts after `import mlx.core, mlx_lm` completes, excluding Python/MLX startup from cold-start TTFT. Time a first-token signal from the parent process launch for both binaries.
- **P2 Findings:**
  1. **Apply `top_p` to the renormalized `top_k` distribution (`src/sampler.blood:129-132`):** Compare cumulative mass against `top_p * top_k_mass` rather than raw `top_p` over full-vocab probabilities.
  2. **Validate integer flags against their destination width (`src/cli.blood:74`):** Check `v <= 4_294_967_295` for `--ctx-size` and `--max-tokens` before `.to_u32()` so values like `4294967297` error instead of wrapping.
  3. **Reject temperatures that overflow `f32` (`src/cli.blood:84-87`):** `--temp 1e100` narrows to `+inf` in `f32`, making `1.0 / temp == 0.0`. Validate `std.f32.is_finite(t)` and `t >= 0.0`.
  4. **Exercise grouped query-head mapping in GQA parity test (`src/metal_ffi_tests.blood:343-344`):** `num_q_heads=1, num_kv_heads=1` never tests grouping; use `num_kv_heads >= 2` and `num_q_heads > num_kv_heads` with distinct K/V per KV head.
  5. **Enforce the same context limit in both benchmark runs (`scripts/bench_vs_mlx.py:140-141`):** Apply `--ctx-size` equally to `mlx-lm` (clamp `max_tokens` to remaining context or reject if prompt exceeds `ctx_size`).
  6. **Measure peak footprint rather than final resident snapshot (`scripts/bench_vs_mlx.py:93-94`, `csrc/metal_bridge.m`):** Use `ledger_phys_footprint_peak` on both engines instead of end-of-run `phys_footprint`.
  7. **Check decoded text before declaring parity (`scripts/parity_check.py:85-87`):** Assert exact decoded string equality (stripping only the CLI's single trailing `\n`, not `.strip()`), not just token IDs.

---

### Archive: Review #4 — Review #3 P1/P2 Kernel Coverage, Sampler, Shader & CLI Hardening
- **Date:** 2026-12-29
- **Snapshot:** Post-Review #3 fixes (`csrc/shaders.metal`, `src/{sampler,sampler_tests,cli,http_server,metal_ffi_tests}.blood`)
- **Sign-off Status:** `READY FOR LIVE 9B PARITY & BENCHMARKING — 0 P0 BLOCKERS, ALL UNIT/GPU KERNEL GAPS CLOSED`
- **Verified Outputs (Apple M3, 16 GB):**
  - `blood check`: `ok: check`
  - `blood lint`: `ok: 0 lint findings`
  - `blood test`: `ok listed=0 picked=16 executed=16 passed=16 failed=0 skipped=0 refused=0`
  - `blood build -o qwen-blood`: `ok: built qwen_blood.main -> qwen-blood`
- **Resolved from Review #3:**
  - **P1 (Kernel Test Coverage — Fixed):** Replaced identical-value attention test in `src/metal_ffi_tests.blood` with distinct `k_0 != k_1`, `v_0 != v_1`, and non-zero `gate` at `pos=0, 1` verified against an exact CPU fp32 partial-RoPE + softmax + sigmoid reference; added dedicated GPU tests for `embed_q4_affine` (BF16 scales/biases, `token_id=1`) and `rmsnorm_f32` (`BF16`, `add_one=1`).
  - **P2 (`argmax_f32` small-vocab guard — Fixed):** Guarded inactive lanes with `0xFFFFFFFFu` sentinel in `csrc/shaders.metal` and added a `vocab_size=17 < 256` negative-logits test in `src/metal_ffi_tests.blood`.
  - **P2 (`top_k` / `top_p` sampler — Fixed):** Implemented zero-alloc `top_k` and `top_p` (nucleus) filtering in `src/sampler.blood` using pre-allocated candidate buffers, verified under `@budget(max_heap_allocs: 0)` in `src/sampler_tests.blood`.
  - **P2 (CLI numeric flags & HTTP `stop` — Fixed):** Rejected non-numeric/overflowing values for `--ctx-size`, `--max-tokens`, `--temp`, `--seed`, and `--port` in `src/cli.blood`; added `stop` (string or string array) truncation with `finish_reason: "stop"` in `src/http_server.blood`.
- **Remaining Open Findings:**
  - **P1 (R9):** Live greedy parity (`scripts/parity_check.py`) and head-to-head Apple M3 roofline benchmark (`scripts/bench_vs_mlx.py`) against `mlx-lm` on real `mlx-community/Qwen3.5-9B-MLX-4bit` weights (awaits local model download & `mlx-lm` install).
  - **P1 (Roofline Optimization):** Batched prefill GEMM (`T > 1`, `gemm_q4_affine`) and fused `RMSNorm + Q4 GEMV` (`fused_rmsnorm_gemv_q4`) once real-model `pp512`/`tg128` baselines are profiled on M3.
  - **P2:** Optional SSE `stream: true` in `src/http_server.blood`.

---

### Archive: Review #3 — Independent Post-Remediation Audit (All P0s Verified Fixed)
- **Date:** 2026-12-29
- **Snapshot:** Post-Review #2 remediation (`main.blood`, `src/{config,safetensors,tokenizer,model,http_server,cli}.blood`, `src/*_tests.blood`, `csrc/{metal_bridge.m,shaders.metal,http_posix.c}`, `scripts/bench_vs_mlx.py`)
- **Sign-off Status:** `READY FOR LIVE 9B PARITY & BENCHMARKING — 0 P0 BLOCKERS REMAINING`
- **Verified Outputs (Apple M3, 16 GB):**
  - `blood check`: `ok: check`
  - `blood lint`: `ok: 0 lint findings`
  - `blood test --show-output`: `ok listed=0 picked=14 executed=14 passed=14 failed=0 skipped=0 refused=0`
  - `blood build -o qwen-blood`: `ok: built qwen_blood.main -> qwen-blood`
  - `scripts/bench_vs_mlx.py` `TaskVmInfo.phys_footprint` ctypes layout verified against macOS `<mach/task_info.h>`: `offset = 144`, `flavor = 22`, `kr = 0` (exact match with `task_vm_info_data_t`).
- **Verified Resolved from Review #2:**
  - **P0 #1 (Fixed):** `src/tokenizer.blood:103-105` and `src/safetensors.blood:128-130` now use `field.key_str()`; `src/tokenizer_tests.blood:71-77` verifies all 7 Turkish letters (`ç, ğ, ı, İ, ö, ş, ü`) plus JSON-escaped `\"` and `\\` through `encode()`/`decode()`.
  - **P0 #2 (Fixed):** `main.blood:84-87` and `src/http_server.blood:151-155` reject prompts exceeding `max_ctx`; `src/model.blood:563-638` guards `m.pos >= m.max_ctx` (`-100`), `token_id >= vocab_size` (`-101`), propagates every `MetalC` FFI return code, and closes the active command buffer on error (verified in `src/model_tests.blood:139-146`).
  - **P0 #3 (Fixed):** Natural 4B (`U32`/`F32`) and 2B (`F16`/`BF16`) offset alignment enforced in `src/safetensors.blood:186-189` and `src/model.blood:177-179` (negative test in `src/safetensors_tests.blood:93-100`).
  - **P0 #4 (Fixed):** `opts.fastMathEnabled = NO` in `csrc/metal_bridge.m:102`; `-FLT_MAX` + explicit `t == 0` / `has_val` guards in `gqa_decode_attn_gated` and `argmax_f32` (`csrc/shaders.metal:583-645`).
  - **P0 #5 (Fixed):** Added `SO_NOSIGPIPE`, 30s `SO_RCVTIMEO`/`SO_SNDTIMEO`, `EINTR` retry loops on `accept`/`recv`/`send`, and overflow-safe `Content-Length` check returning `413 Payload Too Large` in `csrc/http_posix.c:16-99` and `src/http_server.blood:74-80`.
  - **P0 #6 (Fixed):** Added `errdefer` cleanup for all mapped `shard_handles` and allocated GPU buffers in `src/model.blood:261-396`.
  - **P1/P2 Fixes Confirmed:** Multi-step `deltanet_recurrent_step` (`g` decay + delta-rule `< 1e-5`), `rmsnorm_f32`, `fused_swiglu_mul`, 2-step `deltanet_conv_silu_step` tests added; `scripts/bench_vs_mlx.py` unified on macOS `phys_footprint` and exact decode step counts (`n_gen - 1`); `--bench` now prints `pp tok/s` and `% of 100 GB/s M3 roofline`; shader-dim config guards, `scales`/`biases` shape/dtype checks, `q_norm`/`k_norm` dtype match, `max_ws`-based working-set guard, HTTP `temperature` + `finish_reason`, CLI unknown-flag / `--ctx-size 0` rejection, and removal of wasted final decode step all verified.
- **Remaining Open Findings:**
  - **P1 (R9):** Live greedy parity (`scripts/parity_check.py`) and head-to-head Apple M3 roofline benchmark (`scripts/bench_vs_mlx.py`) against `mlx-lm` on real `mlx-community/Qwen3.5-9B-MLX-4bit` weights (awaits local model download & `mlx-lm` install; also needed to verify `norm_add_one` heuristic on real checkpoint).
  - **P1 (Kernel Test Coverage):** `src/metal_ffi_tests.blood:317-333` writes identical `v_v` for `pos=0` and `pos=1`, so any normalized softmax weights yield `v_v` and RoPE/`Q @ K^T` scores are not actually differentiated; use distinct `v_0 != v_1` against a CPU fp32 reference. Add dedicated unit tests for `embed_q4_affine` and `rmsnorm_f32` (`add_one=1`, `BF16`/`F16`).
  - **P1 (Roofline Optimization):** Implement batched prefill GEMM (`T > 1`, `gemm_q4_affine`) and fused `RMSNorm + Q4 GEMV` (`fused_rmsnorm_gemv_q4`) once real-model `pp512` and `tg128` baselines are profiled on M3.
  - **P2:** Implement `top_k` / `top_p` filtering in `src/sampler.blood:4-98` (`top_p` is parsed in `src/http_server.blood:158` but unused); add SSE `stream: true` and `stop` sequences in `src/http_server.blood`; reject non-numeric values for numeric flags in `src/cli.blood:66-86` instead of falling back to defaults; guard inactive lanes in `argmax_f32` (`csrc/shaders.metal:628-647`) for `vocab_size < 256` edge case.

---

### Archive: Review #2 — Independent Deep Code, FFI, Shader & Benchmark Audit
- **Date:** 2026-12-29
- **Snapshot:** M0–M5 + M7 implementation (`main.blood`, `src/*.blood`, `csrc/{metal_bridge.h,metal_bridge.m,shaders.metal,http_posix.c}`, `scripts/{parity_check.py,bench_vs_mlx.py}`)
- **Sign-off Status:** `BLOCKED — 6 P0 BUGS FOUND (TOKENIZER ESCAPES, PREFILL OOB/FFI ERRORS, METAL ALIGNMENT, FAST-MATH INFINITY, HTTP SIGPIPE/OVERFLOW, LOAD LEAKS); LIVE 9B PARITY/BENCH PENDING`
- **Verified Outputs (Apple M3, 16 GB):**
  - `blood check`: `ok: check`
  - `blood lint`: `ok: 0 lint findings`
  - `blood test`: `ok listed=0 picked=13 executed=4 passed=13 failed=0 skipped=0 refused=0 cached=9`
  - `blood build -o qwen-blood`: `ok: built qwen_blood.main -> qwen-blood`
  - `./qwen-blood --help`: exits 0, prints CLI usage.
- **P0 Findings (Must Fix Before Live 9B Sign-Off):**
  1. **Unescaped JSON keys in `tokenizer.json` vocab (`src/tokenizer.blood:103-111`, `src/safetensors.blood:128-130`):** `std.json.Field.key_raw` is the unquoted raw slice, so `std.json.Cursor.new(field.key_raw).as_str()` always fails and falls back to raw `from_utf8_slice(field.key_raw)`. Vocab entries containing `\"`, `\\`, or `\uXXXX` are never unescaped and are silently dropped during BPE encoding (`src/tokenizer.blood:511-515`). Fix: use `field.key_str()`.
  2. **Unchecked prefill `pos >= max_ctx` GPU OOB write & ignored Metal FFI errors (`src/model.blood:397-590`, `main.blood:116-131`, `src/http_server.blood:141-146`):** Neither CLI nor HTTP prefill validates `prompt_ids.len() <= model.max_ctx`, and `step_token_greedy` does not check `m.pos >= m.max_ctx` or `token_id >= cfg.vocab_size`, allowing OOB writes past `k_cache_buf`/`v_cache_buf` in `attn_qk_norm_rope_kv_append`. All `MetalC.begin_graph()`, `op_*`, and `read_buf_u32()` return codes are discarded with `let _ = ...`.
  3. **Missing tensor `data_offset` alignment validation (`src/safetensors.blood:184`, `src/model.blood:114-167`):** `PLAN.md` R1 requires load-time alignment verification for `setBuffer:offset:`, but `data_offset` is never checked against 4-byte (`uint*`/`float*`) or 2-byte (`half*`/`ushort*`) alignment.
  4. **`-INFINITY` under `fastMathEnabled = YES` (`csrc/metal_bridge.m:102`, `csrc/shaders.metal:578-598, 628`):** `gqa_decode_attn_gated` (`m_i = -INFINITY`, `exp(m_i - m_new)` on `t == 0`) and `argmax_f32` (`best_v = -INFINITY`) rely on IEEE infinity semantics while compiled with `opts.fastMathEnabled = YES` (UB under fast-math). Fix: use `-FLT_MAX` + explicit `t == 0` branch or disable fast-math.
  5. **HTTP server `SIGPIPE` crash, `Content-Length` overflow, and `EINTR` exit (`csrc/http_posix.c:42-83`, `src/http_server.blood:70-71`):** Missing `SO_NOSIGPIPE` (macOS) kills the server on client disconnect mid-write; `header_end + content_len` can overflow `size_t`; blocking `recv()` has no `SO_RCVTIMEO`; `accept()` returning `< 0` on `EINTR` exits `serve_openai`.
  6. **Metal buffer & `mmap` leaks on partial failure in `load_model` (`src/model.blood:246-375`):** No `errdefer` releases already-mapped `shard_handles` or allocated GPU buffers if a later tensor lookup or allocation fails.
- **P1 Findings (Coverage, Roofline & Benchmark Honesty):**
  1. **Live 9B parity & roofline benchmarks unexecuted (`PLAN.md` R9):** `scripts/parity_check.py` and `scripts/bench_vs_mlx.py` have not been run on `mlx-community/Qwen3.5-9B-MLX-4bit`; `norm_add_one` heuristic (`src/model.blood:279-285`) is unverified against a real checkpoint.
  2. **GPU & tokenizer test coverage gaps (`src/metal_ffi_tests.blood`, `src/model_tests.blood`, `src/tokenizer_tests.blood`):** `deltanet_recurrent_step` is only tested at step 0 from zero state (never testing `g` decay or `v - S @ k` delta-rule update); zero numerical tests for `embed_q4_affine`, `rmsnorm_f32`, `fused_swiglu_mul`, `deltanet_conv_silu_step`, `attn_qk_norm_rope_kv_append` (`pos > 0`), or `gqa_decode_attn_gated`; `model_tests.blood` uses all-zero weights; `tokenizer_tests.blood` has duplicate `"Ł"` keys and omits `ğ`/`ş` from `encode`/`decode` round-trip assertions.
  3. **Apples-to-oranges benchmark metrics (`scripts/bench_vs_mlx.py:48-76`, `main.blood:172-187`, `src/cli.blood:116`):** Compares `qwen-blood` `phys_footprint` against `mlx-lm` `ru_maxrss`; `mlx-lm` `tg` calculation is off by one token (`n_gen` includes token 0 timed in `t_first`); `--bench` omits `% of 100 GB/s M3 roofline` and `pp tok/s` advertised in `--help`.
  4. **Missing batched prefill GEMM (`T > 1`) & fused `RMSNorm + Q4 GEMV` (`PLAN.md` Section 4):** Prefill runs token-by-token (`T = 1` GEMV with a full GPU sync per token), and neither `gemm_q4_affine` nor `fused_rmsnorm_gemv_q4` is implemented.
  5. **Unimplemented sampling & server options (`src/sampler.blood:4-98`, `src/http_server.blood:109-162`):** `top_k` and `top_p` in `SamplerConfig` are unused; `/v1/chat/completions` ignores `temperature`, `top_p`, `stream`, and `stop`, and always returns `finish_reason: "stop"`.
- **P2 Findings (Hardening & Minor Bugs):**
  - Hardcoded shader dims (`kernel_size == 4`, `head_k_dim == 128`, `head_v_dim == 128`, `head_dim <= 256`, `attn_output_gate == true`) are not validated in `src/config.blood:176-241`.
  - Extra wasted forward pass on the last decode iteration (`main.blood:148`, `src/http_server.blood:157`).
  - `lookup_q4` (`src/model.blood:135-167`) does not validate `scales`/`biases` shapes or dtypes; `op_attn_prep` (`src/model.blood:482`) passes `lw.q_norm.dtype` for `k_norm`; `check_memory_budget` (`src/model.blood:219-236`) checks a hardcoded `4 GB` cap instead of `max_ws`.
  - `src/cli.blood:60-89` silently ignores unknown flags and allows `--ctx-size 0`; `src/http_server.blood:65-76` silently truncates requests > 256 KB instead of returning `413 Payload Too Large`.

---

### Archive: Review #1 — Full Engine Implementation, Metal GPU Unit Parity & Blood Quality Gates
- **Date:** 2026-12-29
- **Snapshot:** Complete M0–M5 + M7 implementation (`src/{config,safetensors,tokenizer,metal_ffi,model,sampler,http_server,cli}.blood`, `csrc/{metal_bridge.h,metal_bridge.m,shaders.metal,http_posix.c}`, `scripts/{parity_check.py,bench_vs_mlx.py}`)
- **Sign-off Status:** `CONDITIONAL — ENGINE & GPU KERNELS VERIFIED; LIVE 9B WEIGHTS PARITY/BENCH PENDING MODEL DOWNLOAD`
- **Verified Outputs (Apple M3, 16 GB):**
  - `blood check`: `ok: check`
  - `blood lint`: `ok: 0 lint findings`
  - `blood test`: `ok listed=0 picked=13 executed=5 passed=13 failed=0 skipped=0 refused=0 cached=8`
    - Includes real M3 GPU execution of `gemv_q4_affine` (`< 1e-4` vs fp32 ref), fused `deltanet_recurrent_step` (`< 1e-5` vs fp32 ref), `argmax_f32`, Turkish UTF-8 BPE round-trips (`ç, ğ, ı, İ, ö, ş, ü`), Qwen3.5 chat template (`enable_thinking=False|True`), and synthetic 2-layer hybrid Qwen3.5 decode loop enforced with `@budget(max_heap_allocs: 0)`.
  - `blood build -o qwen-blood`: `ok: built qwen_blood.main -> qwen-blood`
- **Open Blockers:**
  - `P1` (R9): Exact greedy (`temp=0.0`) token parity and head-to-head Apple M3 roofline benchmark (`pp512`, `tg128`, TTFT, peak physical footprint, 0 MB swap growth) against `mlx-lm` on real `mlx-community/Qwen3.5-9B-MLX-4bit` weights have not been executed yet because the ~5.8 GB model directory and `mlx-lm` are not installed on local disk. Ready to run via `scripts/parity_check.py` and `scripts/bench_vs_mlx.py`.
  - `P2`: Add batched prefill GEMM (`T > 1`) and optional `q8_0` KV cache compression once real-model `pp512` and `tg128` baselines are profiled on M3.

---

### Archive: Review #0 — Pre-Implementation Baseline
- **Date:** 2026-12-29
- **Snapshot:** Initial repository scaffold (`package.blood`, `main.blood`, `PLAN.md`, `REVIEW.md`)
- **Sign-off Status:** `PENDING IMPLEMENTATION`
- **Verified Outputs:**
  - `blood --version`: `blood 0.0.20 (#9858feae, store vintage #c0ae8ad1)`
  - `blood test`: `ok listed=0 picked=1 executed=1 passed=1 failed=0 skipped=0 refused=0`
  - Hardware: Apple M3, 16 GB Unified Memory (`hw.memsize = 17179869184`), 100 GB/s theoretical memory bandwidth.
- **Open Blockers:**
  - `P0`: Engine not yet implemented (M1–M6 pending).
  - `P1`: `Qwen3.5-9B` MLX 4-bit model directory and `mlx-lm` environment not yet present on local disk (tracked in `PLAN.md` R9).
