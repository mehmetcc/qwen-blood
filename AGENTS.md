# AGENTS.md

This is a Blood (`v0.0.20`) package (`package.blood` + `.blood` files + macOS Objective-C/Metal FFI under `csrc/`).

## Blood Commands
- `blood guide` / `blood guide std` / `blood guide style` / `blood guide ffi` for language rules and stdlib signatures.
- `blood map --outline [FILE]` and `blood show SYM` to inspect definitions without reading whole files.
- Inner loop: `blood test` (auto-syncs disk edits).
- Finish gate: `blood check && blood lint && blood test && blood build -o ./qwen-blood`.

## Hardware & Memory Safety Constraints (Apple M3 16 GB Target)
- **Zero-copy unified memory only:** Model weights live in read-only file-backed `mmap(..., PROT_READ, MAP_PRIVATE)` shards wrapped once via `newBufferWithBytesNoCopy` (`MTLResourceStorageModeShared`). Never copy weights into anonymous RAM and never `mlock` the model file.
- **Zero OS swap by design:** Pre-allocate compact KV caches (`8` full-attention layers), fixed `fp32` DeltaNet states (`24` linear-attention layers, `48 MB`), and a single shared scratch arena once at startup; guard `--ctx-size` against `MTLDevice.recommendedMaxWorkingSetSize`; perform zero disk writes during inference.
- **Zero per-token heap allocations:** Keep the decode hot loop (`QwenModel.step_token_greedy`) allocation-free and verified via `@budget(max_heap_allocs: 0)` in `src/model_tests.blood`.
- **Keep `PLAN.md` and `REVIEW.md` current:** Follow the Reviewing Agent Guidelines in `REVIEW.md` and update `PLAN.md`'s risk tracker for any systemic issue.

## Codebase Quick Index
- **Entry & CLI:** `main.blood`, `src/cli.blood`, `src/http_server.blood`, `csrc/http_posix.c`.
- **Config & Weights:** `src/config.blood`, `src/safetensors.blood`, `src/safetensors_tests.blood`.
- **Tokenizer & Chat:** `src/tokenizer.blood`, `src/tokenizer_tests.blood`.
- **Decoder & Sampler:** `src/model.blood`, `src/model_tests.blood`, `src/sampler.blood`, `src/sampler_tests.blood`.
- **Metal FFI & Shaders:** `src/metal_ffi.blood`, `src/metal_ffi_tests.blood`, `csrc/metal_bridge.h`, `csrc/metal_bridge.m`, `csrc/shaders.metal`.
- **Parity & Benchmarks:** `scripts/parity_check.py`, `scripts/bench_vs_mlx.py`.

## Git Commit Attribution
- Every commit authored or assisted by an AI coding agent should attribute the agent cleanly using `Co-authored-by:` (and `Signed-off-by:` when appropriate) with the agent's **official GitHub noreply identity** (or verified vendor account) so commits link to the right profile in GitHub's commit history and Contributors tab.
- Never guess an unverified email or generic domain (which can accidentally link to an unrelated personal GitHub account); verify the target GitHub account/noreply address if unsure.
