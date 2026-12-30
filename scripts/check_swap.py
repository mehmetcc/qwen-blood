#!/usr/bin/env python3
"""Run a multi-turn 8K-context request and check host-wide swap and pageouts."""
import argparse
import json
import re
import socket
import subprocess
import time
from http.client import HTTPConnection

from bench_vs_mlx import swap_used_mb


def counters():
    stats = subprocess.check_output(["vm_stat"], text=True)
    return swap_used_mb(), int(re.search(r"^Pageouts:\s*(\d+)", stats, re.M)[1])


def chat(port, messages):
    conn = HTTPConnection("127.0.0.1", port, timeout=3600)
    try:
        conn.request("POST", "/v1/chat/completions",
                     json.dumps({"messages": messages, "max_tokens": 1}),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = json.loads(response.read())
        if response.status != 200:
            raise RuntimeError(data)
        return data
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="./qwen-blood")
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=18192)
    args = parser.parse_args()
    initial_swap, initial_pages = counters()

    def check(stage):
        swap, pages = counters()
        print(f"{stage}: host swap {swap:.2f} MiB ({swap-initial_swap:+.2f}), "
              f"pageouts {pages} ({pages-initial_pages:+d})", flush=True)
        if swap > initial_swap or pages > initial_pages:
            raise SystemExit("Host-wide zero-growth gate failed. Process attribution requires separate evidence.")

    # Refuse to contact a pre-existing listener.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.port))
    proc = subprocess.Popen([args.binary, "--model", args.model, "--serve", "--port",
                             str(args.port), "--ctx-size", "8192"])
    try:
        for _ in range(300):
            if proc.poll() is not None:
                raise RuntimeError(f"Server exited {proc.returncode}")
            try:
                with socket.create_connection(("127.0.0.1", args.port), timeout=1):
                    break
            except ConnectionRefusedError:
                time.sleep(0.1)
        else:
            raise RuntimeError("Server startup timed out")
        check("loaded")
        messages = [{"role": "user", "content": "Merhaba!"}]
        first = chat(args.port, messages)
        check("turn 1")
        messages.extend([first["choices"][0]["message"],
                         {"role": "user", "content": " x" * 8100}])
        second = chat(args.port, messages)
        length = second["usage"]["prompt_tokens"]
        if not 8000 <= length <= 8192:
            raise RuntimeError(f"Expected 8000..8192 prompt IDs, got {length}")
        check(f"turn 2 ({length} prompt IDs)")
    finally:
        proc.terminate()
        proc.wait()


if __name__ == "__main__":
    main()
