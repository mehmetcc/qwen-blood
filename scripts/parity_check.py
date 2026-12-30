#!/usr/bin/env python3
"""Exact greedy (temp=0.0) token & text parity harness: qwen-blood vs mlx-lm.

Runs both engines on the EXACT same MLX 4-bit Qwen3.5-9B model directory with identical
chat messages, enable_thinking flag, and max_tokens, then compares generated token IDs
token-by-token.
"""
from __future__ import annotations

import argparse
import subprocess
import sys


def run_qwen_blood(binary: str, model_dir: str, prompt: str, max_tokens: int, enable_thinking: bool) -> tuple[list[int], str]:
    cmd = [
        binary,
        "--model", model_dir,
        "--prompt", prompt,
        "--max-tokens", str(max_tokens),
        "--temp", "0.0",
        "--dump-tokens",
    ]
    if enable_thinking:
        cmd.append("--enable-thinking")
    proc = subprocess.run(cmd, capture_output=True, check=True)
    tokens = None
    for line in proc.stderr.decode().splitlines():
        if line.startswith("[tokens]"):
            tokens = [int(x) for x in line.split()[1:]]
    if tokens is None or not proc.stdout.endswith(b"\n"):
        raise ValueError("Incomplete Blood token dump or output")
    return tokens, proc.stdout[:-1].decode("utf-8")


def run_mlx_lm(model_dir: str, prompt: str, max_tokens: int, enable_thinking: bool) -> tuple[list[int], str]:
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import generate_step

    model, tokenizer = load(model_dir)
    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    prompt_ids = mx.array(tokenizer.encode(formatted))
    gen_ids: list[int] = []
    for token, _ in generate_step(prompt_ids, model, max_tokens=max_tokens):
        tok_id = int(token)
        if tok_id in tokenizer.eos_token_ids:
            break
        gen_ids.append(tok_id)
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return gen_ids, text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="./qwen-blood")
    ap.add_argument("--model", required=True, help="Path to MLX 4-bit Qwen3.5-9B model directory")
    ap.add_argument("--prompt", default="Türkiye Cumhuriyeti ne zaman kuruldu? Kısaca açıkla.")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--enable-thinking", action="store_true")
    args = ap.parse_args()

    print(f"[parity] Model: {args.model}")
    print(f"[parity] Prompt: {args.prompt!r} (max_tokens={args.max_tokens}, thinking={args.enable_thinking})")

    qb_ids, qb_text = run_qwen_blood(args.binary, args.model, args.prompt, args.max_tokens, args.enable_thinking)
    mlx_ids, mlx_text = run_mlx_lm(args.model, args.prompt, args.max_tokens, args.enable_thinking)

    print(f"\n--- qwen-blood ({len(qb_ids)} tokens) ---\n{qb_text}")
    print(f"\n--- mlx-lm ({len(mlx_ids)} tokens) ---\n{mlx_text}")

    min_len = min(len(qb_ids), len(mlx_ids))
    first_diff = None
    for i in range(min_len):
        if qb_ids[i] != mlx_ids[i]:
            first_diff = i
            break

    if first_diff is None and len(qb_ids) == len(mlx_ids):
        if qb_text != mlx_text:
            print(f"[FAIL] Decoded text differs for identical IDs: Blood {qb_text!r}, MLX {mlx_text!r}")
            return 1
        print(f"\n[PASS] Exact 100% greedy token and text parity ({len(qb_ids)}/{len(mlx_ids)} tokens identical)!")
        return 0

    print(f"\n[FAIL] Token divergence at index {first_diff}: qwen-blood={qb_ids[:10]} vs mlx-lm={mlx_ids[:10]}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
