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
from dataclasses import dataclass
from statistics import median
import re
import subprocess
import sys
import time


def swap_used_mb() -> float:
    out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
    m = re.search(r"used\s*=\s*([0-9.,]+)M", out)
    if not m:
        raise RuntimeError(f"Unrecognized vm.swapusage: {out!r}")
    return float(m.group(1).replace(",", "."))


@dataclass
class Measurement:
    prompt_ids: tuple[int, ...]
    steps: int
    pp_ms: int
    tg: float
    ttft_ms: float


def timed_run(command: list[str], metric_prefix: str) -> Measurement:
    swap0 = swap_used_mb()
    start = time.perf_counter()
    first = None
    metrics = ""
    diagnostics = []
    prompt_ids = ()
    with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) as proc:
        for raw in proc.stderr:
            if raw == b"[first-token]\n":
                first = time.perf_counter()
                continue
            line = raw.decode(errors="replace").rstrip()
            if line.startswith("[prompt-ids] "):
                prompt_ids = tuple(map(int, line.split()[1:]))
            elif line.startswith(metric_prefix):
                metrics = line
            else:
                diagnostics.append(line)
        if proc.wait():
            raise RuntimeError("\n".join(diagnostics) or f"{command[0]} exited {proc.returncode}")
    wall = time.perf_counter() - start
    counts = re.search(r"pp=(\d+)tok\((\d+)ms.*tg=(\d+)steps.*?, ([\d.]+) tok/s", metrics)
    if first is None or counts is None or len(prompt_ids) != int(counts[1]) or not re.search(r"peak_phys=[1-9]\d*MB", metrics):
        raise RuntimeError(f"Incomplete benchmark from {command[0]}: {metrics}")
    swap_delta = swap_used_mb() - swap0
    print(f"{metrics} launch_ttft={(first-start)*1000:.1f}ms wall={wall:.2f}s host_swap_change={swap_delta:+.1f}MiB")
    return Measurement(prompt_ids, int(counts[3]), int(counts[2]), float(counts[4]), (first-start)*1000)


def bench_qwen_blood(binary: str, model_dir: str, prompt: str, max_tokens: int, ctx_size: int) -> Measurement:
    return timed_run([
        binary, "--model", model_dir, "--prompt", prompt, "--max-tokens", str(max_tokens),
        "--ctx-size", str(ctx_size), "--temp", "0.0", "--bench",
    ], "[bench]")


def bench_mlx_lm(python_bin: str, model_dir: str, prompt: str, max_tokens: int, ctx_size: int) -> Measurement:
    code = f"""
import ctypes, sys, time, mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step

# Prefix of the macOS task_vm_info structure through the lifetime footprint peak.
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
    # Request a complete revision so the kernel includes the ledger fields.
    storage = (ctypes.c_uint32 * 1024)()
    count = ctypes.c_uint32(len(storage))
    kr = libc.task_info(libc.mach_task_self(), 22, storage, ctypes.byref(count))
    if kr or count.value * 4 < ctypes.sizeof(TaskVmInfo):
        raise RuntimeError("task_info did not return the lifetime physical footprint")
    return TaskVmInfo.from_buffer(storage).ledger_phys_footprint_peak / (1024 * 1024)

t0 = time.perf_counter()
model, tokenizer = load({model_dir!r})
t_load = time.perf_counter()
msgs = [{{"role": "user", "content": {prompt!r}}}]
text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
ids = tokenizer.encode(text)
print("[prompt-ids]", *ids, file=sys.stderr)
prompt_ids = mx.array(ids)
if len(prompt_ids) > {ctx_size}:
    raise ValueError("prompt exceeds context")
limit = min({max_tokens}, {ctx_size} - len(prompt_ids) + 1)
t_pp_start = time.perf_counter()
t_first = None
n_gen = 0
for tok, _ in generate_step(prompt_ids, model, max_tokens=limit):
    token_id = int(tok)
    if t_first is None:
        t_first = time.perf_counter()
        print("[first-token]", file=sys.stderr, flush=True)
    n_gen += 1
    if token_id in tokenizer.eos_token_ids:
        break
t_end = time.perf_counter()
pp_s = max(1e-6, (t_first or t_end) - t_pp_start)
decode_steps = max(0, n_gen - 1)
tg_s = max(1e-6, t_end - (t_first or t_load))
tg_tok_s = decode_steps / tg_s
bw_gbs = tg_tok_s * 5.45
print(f"[mlx-lm] load={{(t_load-t0)*1000:.0f}}ms pp={{len(prompt_ids)}}tok({{pp_s*1000:.0f}}ms, {{len(prompt_ids)/pp_s:.1f}} tok/s) tg={{decode_steps}}steps/{{n_gen}}tok({{tg_s*1000:.0f}}ms, {{tg_tok_s:.1f}} tok/s, ~{{bw_gbs:.1f}} GB/s = {{bw_gbs:.0f}}% of 100 GB/s M3 roofline) peak_phys={{phys_footprint_mb():.0f}}MB", file=sys.stderr)
"""
    return timed_run([python_bin, "-c", code], "[mlx-lm]")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="./qwen-blood")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="Atatürk ilke ve inkılaplarının temel esaslarını maddeler halinde açıkla.")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--ctx-size", type=int, default=8192)
    ap.add_argument("--pairs", type=int, default=4, help="Measured pairs after one warm-up pair, alternating order")
    args = ap.parse_args()

    if args.max_tokens < 1 or args.ctx_size < 1 or args.pairs < 2:
        ap.error("positive token limits and at least two measured pairs are required")
    runners = {
        "Blood": lambda: bench_qwen_blood(args.binary, args.model, args.prompt, args.max_tokens, args.ctx_size),
        "MLX": lambda: bench_mlx_lm(args.python, args.model, args.prompt, args.max_tokens, args.ctx_size),
    }
    samples = {name: [] for name in runners}
    for pair in range(args.pairs + 1):
        label = "warm-up, initial file-cache state uncontrolled" if pair == 0 else f"measured pair {pair}"
        print(label, flush=True)
        names = list(runners) if pair % 2 else list(reversed(runners))
        results = {name: runners[name]() for name in names}
        qb, mlx = results["Blood"], results["MLX"]
        if qb.prompt_ids != mlx.prompt_ids or qb.steps != mlx.steps:
            raise SystemExit("Incomparable prompt IDs or decode-step counts")
        if pair:
            for name, result in results.items():
                samples[name].append(result)
    for name, runs in samples.items():
        print(f"{name} fresh processes, warmed file cache, n={len(runs)}")
        for field, unit in (("ttft_ms", "ms"), ("pp_ms", "ms"), ("tg", "tok/s")):
            values = [getattr(run, field) for run in runs]
            print(f"  {field}: median {median(values):.2f} {unit}, range {min(values):.2f}–{max(values):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
