"""Reproduce FlashInfer Paper Fig. 7: End-to-End SGLang Serving (FlashInfer vs. Triton)
on Llama-3.1-8B-Instruct (1x NVIDIA H100 80GB HBM3) via Modal.

Tests both attention backends (--attention-backend triton vs. flashinfer) on identical
workloads:
  1. ShareGPT-style (variable input 64..1024, output 64..256, Poisson arrival 12 req/s)
  2. Variable (input U(512, 2048), output 256, Poisson arrival 8 req/s — Paper Sec 4.1)

Saves raw measurements to results/e2e_results.json.

Usage:
    modal run run_e2e_sglang.py
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("flashinfer-e2e-sglang-repro")

image = modal.Image.from_registry(
    "lmsysorg/sglang:v0.4.7.post1-cu124",
    add_python="3.11",
)
hf_vol = modal.Volume.from_name("hf-cache-flashinfer", create_if_missing=True)

E2E_SCRIPT = r'''
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
import numpy as np
import aiohttp

MODEL = "NousResearch/Meta-Llama-3.1-8B-Instruct"
PORT = 30000
BASE_URL = f"http://127.0.0.1:{PORT}"


def wait_for_server(proc, timeout_s: int = 240) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"SGLang server exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError("SGLang server did not become healthy in time")


def build_requests(workload: str, n_req: int, seed: int = 42):
    """Build deterministic unique-token requests so both backends execute identical lengths."""
    rng = np.random.default_rng(seed)
    reqs = []
    for i in range(n_req):
        if workload == "ShareGPT":
            in_len = int(np.clip(rng.lognormal(mean=5.6, sigma=0.75), 64, 1536))
            out_len = int(np.clip(rng.lognormal(mean=4.9, sigma=0.55), 48, 320))
        elif workload == "Variable":
            # Paper Fig. 7 & Table 6: U(512, 2048), output=256
            in_len = int(rng.integers(512, 2049))
            out_len = 256
        else:
            # Paper Table 6 & 7: Long Variable U(4096, 16384), output=256
            in_len = int(rng.integers(4096, 16385))
            out_len = 256
        input_ids = rng.integers(1000, 30000, size=in_len).tolist()
        reqs.append((input_ids, out_len))
    return reqs


async def send_one(session: aiohttp.ClientSession, input_ids: list[int], out_len: int):
    payload = {
        "input_ids": input_ids,
        "sampling_params": {
            "max_new_tokens": out_len,
            "ignore_eos": True,
            "temperature": 0.0,
        },
        "stream": True,
    }
    t_start = time.perf_counter()
    ttft = None
    chunk_times = []
    prev_tokens = 0
    itls = []

    async with session.post(f"{BASE_URL}/generate", json=payload) as resp:
        resp.raise_for_status()
        async for raw_line in resp.content:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            now = time.perf_counter()
            try:
                obj = json.loads(data_str)
                cur_tokens = obj.get("meta_info", {}).get("completion_tokens", prev_tokens + 1)
            except Exception:
                cur_tokens = prev_tokens + 1

            if ttft is None:
                ttft = (now - t_start) * 1000.0
                chunk_times.append(now)
                prev_tokens = max(1, cur_tokens)
            else:
                delta_tok = max(1, cur_tokens - prev_tokens)
                dt_ms = (now - chunk_times[-1]) * 1000.0
                itls.append(dt_ms / delta_tok)
                chunk_times.append(now)
                prev_tokens = cur_tokens

    t_end = time.perf_counter()
    total_ms = (t_end - t_start) * 1000.0
    # Average per-request ITL = (total_ms - ttft) / max(1, out_len - 1)
    req_avg_itl = (total_ms - (ttft or 0.0)) / max(1, prev_tokens - 1)
    return {
        "ttft_ms": ttft or total_ms,
        "req_avg_itl_ms": req_avg_itl,
        "token_itls_ms": itls,
        "out_tokens": prev_tokens,
        "total_ms": total_ms,
    }


async def warmup_server():
    """Run short + medium + long warmup requests so FlashInfer/Triton JIT kernels are 100% compiled."""
    rng = np.random.default_rng(7)
    timeout = aiohttp.ClientTimeout(total=600)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        t0 = time.perf_counter()
        for wlen in [128, 1024, 4096]:
            ids = rng.integers(1000, 30000, size=wlen).tolist()
            await send_one(session, ids, 32)
        # Small concurrent burst warmup for batched decode kernels
        burst = [send_one(session, rng.integers(1000, 30000, size=512).tolist(), 32) for _ in range(8)]
        await asyncio.gather(*burst)
        warm_s = time.perf_counter() - t0
        print(f"    [Warmup  ] completed in {warm_s:.2f}s (includes any cold JIT compile)")
        return round(warm_s, 2)


async def run_workload(workload: str, n_req: int, req_rate: float):
    reqs = build_requests(workload, n_req, seed=42)
    rng = np.random.default_rng(123)
    inter_arrivals = rng.exponential(1.0 / req_rate, size=n_req)

    timeout = aiohttp.ClientTimeout(total=600)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        t0 = time.perf_counter()
        tasks = []
        for idx, (inp, out_len) in enumerate(reqs):
            if idx > 0:
                await asyncio.sleep(float(inter_arrivals[idx]))
            tasks.append(asyncio.create_task(send_one(session, inp, out_len)))
        results = await asyncio.gather(*tasks)
        elapsed_s = time.perf_counter() - t0

    ttfts = [r["ttft_ms"] for r in results]
    all_itls = [x for r in results for x in r["token_itls_ms"]]
    req_itls = [r["req_avg_itl_ms"] for r in results]
    total_out_toks = sum(r["out_tokens"] for r in results)

    summary = {
        "n_requests": n_req,
        "req_rate": req_rate,
        "median_ttft_ms": round(float(np.median(ttfts)), 2),
        "p99_ttft_ms": round(float(np.percentile(ttfts, 99)), 2),
        "median_itl_ms": round(float(np.median(all_itls)) if all_itls else float(np.median(req_itls)), 2),
        "mean_req_itl_ms": round(float(np.mean(req_itls)), 2),
        "output_tok_per_s": round(total_out_toks / elapsed_s, 1),
        "elapsed_s": round(elapsed_s, 2),
    }
    print(
        f"    [{workload:8s}] Median ITL={summary['median_itl_ms']:6.2f} ms (req-avg {summary['mean_req_itl_ms']:5.2f} ms) | "
        f"Median TTFT={summary['median_ttft_ms']:6.2f} ms (P99 {summary['p99_ttft_ms']:6.2f} ms) | "
        f"Throughput={summary['output_tok_per_s']:6.1f} tok/s"
    )
    return summary


def bench_backend(backend: str) -> dict:
    print(f"\n=== Launching SGLang server (backend={backend}) ===")
    cmd = [
        "/usr/bin/python3", "-m", "sglang.launch_server",
        "--model-path", MODEL,
        "--attention-backend", backend,
        "--port", str(PORT),
        "--host", "127.0.0.1",
        "--dtype", "float16",
        "--mem-fraction-static", "0.85",
        "--log-level", "warning",
    ]
    log_file = open(f"/tmp/sglang_{backend}.log", "w")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    try:
        wait_for_server(proc, timeout_s=300)
        print(f"  Server ({backend}) healthy! Warming up & running workloads...")
        warm_s = asyncio.run(warmup_server())
        w_share = asyncio.run(run_workload("ShareGPT", n_req=64, req_rate=16.0))
        w_var = asyncio.run(run_workload("Variable", n_req=48, req_rate=10.0))
        w_long = asyncio.run(run_workload("LongVar", n_req=24, req_rate=2.0))
        return {"warmup_s": warm_s, "ShareGPT": w_share, "Variable": w_var, "LongVar": w_long}
    except Exception as e:
        log_file.flush()
        print(f"ERROR in backend={backend}: {e}")
        print(open(f"/tmp/sglang_{backend}.log").read()[-3000:])
        raise
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        log_file.close()
        time.sleep(4.0)


def main():
    import torch
    props = torch.cuda.get_device_properties(0)
    t0 = time.time()
    res = {
        "hardware": {
            "gpu_name": props.name,
            "model": MODEL,
            "dtype": "float16",
        },
        "triton": bench_backend("triton"),
        "flashinfer": bench_backend("flashinfer"),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"\nALL E2E SGLANG BENCHMARKS COMPLETED IN {res['elapsed_sec']}s")
    with open("/tmp/e2e_results.json", "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
'''


@app.function(
    gpu="H100",
    image=image,
    volumes={"/root/.cache/huggingface": hf_vol},
    timeout=900,
)
def run_sglang_e2e() -> dict:
    import subprocess

    script_path = Path("/tmp/bench_e2e.py")
    script_path.write_text(E2E_SCRIPT, encoding="utf-8")
    proc = subprocess.run(
        ["/usr/bin/python3", str(script_path)],
        text=True,
        capture_output=True,
    )
    print(proc.stdout)
    if proc.returncode != 0:
        print("STDERR:\n", proc.stderr)
        raise RuntimeError(f"SGLang E2E benchmark failed with exit code {proc.returncode}")
    hf_vol.commit()
    return json.loads(Path("/tmp/e2e_results.json").read_text(encoding="utf-8"))


@app.local_entrypoint()
def main():
    results = run_sglang_e2e.remote()
    out_dir = (Path(__file__).resolve().parent / "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "e2e_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved E2E SGLang benchmark results to {out_path.resolve()}")
