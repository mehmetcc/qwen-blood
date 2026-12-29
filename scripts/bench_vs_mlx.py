#!/usr/bin/env python3
"""Head-to-head Apple M3 roofline benchmark: qwen-blood vs mlx-lm.

Measures on the EXACT same MLX 4-bit Qwen3.5-9B model directory:
  - Cold-start TTFT (process start -> first token)
  - Decode throughput (tg128, tok/s and achieved GB/s as % of 100 GB/s M3 roofline)
  - Peak physical footprint (MB)
  - macOS swap delta (MB via `sysctl vm.swapusage`)
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time


def swap_used_mb() -> float:
    out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
    m = re.search(r"used\s*=\s*([0-9.,]+)M", out)
    if not m:
        return 0.0
    return float(m.group(1).replace(",", "."))


def bench_qwen_blood(binary: str, model_dir: str, prompt: str, max_tokens: int, ctx_size: int) -> dict[str, float]:
    swap0 = swap_used_mb()
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            binary,
            "--model", model_dir,
            "--prompt", prompt,
            "--max-tokens", str(max_tokens),
            "--ctx-size", str(ctx_size),
            "--temp", "0.0",
            "--bench",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    wall_s = time.perf_counter() - t0
    swap1 = swap_used_mb()
    bench_line = ""
    for line in proc.stderr.splitlines():
        if line.startswith("[bench]"):
            bench_line = line
    print(f"[qwen-blood] {bench_line} (wall={wall_s:.2f}s, sysctl_swap_delta={max(0.0, swap1 - swap0):.1f}MB)")
    return {"wall_s": wall_s, "swap_delta_mb": max(0.0, swap1 - swap0)}


def bench_mlx_lm(python_bin: str, model_dir: str, prompt: str, max_tokens: int) -> dict[str, float]:
    swap0 = swap_used_mb()
    code = f"""
import ctypes, time, mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step

# Query exact macOS phys_footprint via task_info(TASK_VM_INFO) — identical metric to qwen-blood!
class TaskVmInfo(ctypes.Structure):
    _fields_ = [
        ("virtual_size", ctypes.c_uint64),
        ("region_count", ctypes.c_int32),
        ("page_size", ctypes.c_int32),
        ("resident_size", ctypes.c_uint64),
        ("resident_size_peak", ctypes.c_uint64),
        ("device", ctypes.c_uint64),
        ("device_peak", ctypes.c_uint64),
        ("internal", ctypes.c_uint64),
        ("internal_peak", ctypes.c_uint64),
        ("external", ctypes.c_uint64),
        ("external_peak", ctypes.c_uint64),
        ("reusable", ctypes.c_uint64),
        ("reusable_peak", ctypes.c_uint64),
        ("purgeable_volatile_pmap", ctypes.c_uint64),
        ("purgeable_volatile_resident", ctypes.c_uint64),
        ("purgeable_volatile_virtual", ctypes.c_uint64),
        ("compressed", ctypes.c_uint64),
        ("compressed_peak", ctypes.c_uint64),
        ("compressed_lifetime", ctypes.c_uint64),
        ("phys_footprint", ctypes.c_uint64),
        ("min_address", ctypes.c_uint64),
        ("max_address", ctypes.c_uint64),
        ("ledger_phys_footprint_peak", ctypes.c_int64),
    ]

def phys_footprint_mb():
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    info = TaskVmInfo()
    count = ctypes.c_uint32(ctypes.sizeof(info) // 4)
    kr = libc.task_info(libc.mach_task_self(), 22, ctypes.byref(info), ctypes.byref(count))
    return (info.phys_footprint / (1024 * 1024)) if kr == 0 else 0.0

t0 = time.perf_counter()
model, tokenizer = load({model_dir!r})
t_load = time.perf_counter()
msgs = [{{"role": "user", "content": {prompt!r}}}]
text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
prompt_ids = mx.array(tokenizer.encode(text))
t_pp_start = time.perf_counter()
t_first = None
n_gen = 0
for tok, _ in generate_step(prompt_ids, model, max_tokens={max_tokens}):
    if t_first is None:
        t_first = time.perf_counter()
    n_gen += 1
    if int(tok) in tokenizer.eos_token_ids:
        break
t_end = time.perf_counter()
pp_s = max(1e-6, (t_first or t_end) - t_pp_start)
decode_steps = max(0, n_gen - 1)
tg_s = max(1e-6, t_end - (t_first or t_load))
tg_tok_s = decode_steps / tg_s
bw_gbs = tg_tok_s * 5.45
print(f"[mlx-lm] load={{(t_load-t0)*1000:.0f}}ms ttft={{((t_first or t_end)-t0)*1000:.0f}}ms pp={{len(prompt_ids)}}tok({{pp_s*1000:.0f}}ms, {{len(prompt_ids)/pp_s:.1f}} tok/s) tg={{decode_steps}}steps/{{n_gen}}tok({{tg_s*1000:.0f}}ms, {{tg_tok_s:.1f}} tok/s, ~{{bw_gbs:.1f}} GB/s = {{bw_gbs:.0f}}% of 100 GB/s M3 roofline) phys={{phys_footprint_mb():.0f}}MB")
"""
    t0 = time.perf_counter()
    proc = subprocess.run([python_bin, "-c", code], capture_output=True, text=True, check=True)
    wall_s = time.perf_counter() - t0
    swap1 = swap_used_mb()
    for line in proc.stdout.splitlines():
        if line.startswith("[mlx-lm]"):
            print(f"{line} (wall={wall_s:.2f}s, sysctl_swap_delta={max(0.0, swap1 - swap0):.1f}MB)")
    return {"wall_s": wall_s, "swap_delta_mb": max(0.0, swap1 - swap0)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="./qwen-blood")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="Atatürk ilke ve inkılaplarının temel esaslarını maddeler halinde açıkla.")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--ctx-size", type=int, default=8192)
    args = ap.parse_args()

    print("=== Apple M3 Roofline Benchmark (100 GB/s ceiling; ~5.8 GB Qwen3.5-9B 4-bit => ~17.2 tok/s hard limit) ===")
    bench_qwen_blood(args.binary, args.model, args.prompt, args.max_tokens, args.ctx_size)
    bench_mlx_lm(args.python, args.model, args.prompt, args.max_tokens)
    return 0


if __name__ == "__main__":
    sys.exit(main())
