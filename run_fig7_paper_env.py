"""Paper-matched Fig. 7 reproduction: SGLang v0.3.4 (FlashInfer vs. Triton v3.0)
on CUDA 12.4 + PyTorch 2.4.0 using real ShareGPT and Variable U(512, 2048) workloads.

Runs:
  - Llama-3.1-8B-Instruct (FP16) on 1x NVIDIA H100 80GB SXM
  - Llama-3.1-70B-Instruct (FP16, TP=4) on 4x NVIDIA H100 80GB SXM

Usage:
    modal run run_fig7_paper_env.py
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("flashinfer-fig7-paper-env")

image = modal.Image.from_registry(
    "lmsysorg/sglang:v0.3.4-cu124",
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
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

MODEL = os.environ["BENCH_MODEL"]
TP_SIZE = int(os.environ["BENCH_TP_SIZE"])
N_SHAREGPT = int(os.environ["BENCH_N_SHAREGPT"])
RATE_SHAREGPT = float(os.environ["BENCH_RATE_SHAREGPT"])
N_VARIABLE = int(os.environ["BENCH_N_VARIABLE"])
RATE_VARIABLE = float(os.environ["BENCH_RATE_VARIABLE"])
PORT = 30000
BASE_URL = f"http://127.0.0.1:{PORT}"


def wait_for_server(proc, timeout_s: int = 600) -> None:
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


def load_real_sharegpt_requests(tokenizer, n_req: int, seed: int = 42):
    """Load real prompts and target output lengths from anon8231489123/ShareGPT_Vicuna_unfiltered."""
    path = hf_hub_download(
        repo_id="anon8231489123/ShareGPT_Vicuna_unfiltered",
        filename="ShareGPT_V3_unfiltered_cleaned_split.json",
        repo_type="dataset",
    )
    with open(path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(dataset))
    reqs = []
    for idx in order:
        convs = dataset[int(idx)].get("conversations", [])
        if len(convs) < 2:
            continue
        prompt_txt = convs[0].get("value", "")
        reply_txt = convs[1].get("value", "")
        if not prompt_txt or not reply_txt:
            continue
        in_ids = tokenizer.encode(prompt_txt, add_special_tokens=True)
        out_ids = tokenizer.encode(reply_txt, add_special_tokens=False)
        if 32 <= len(in_ids) <= 2048 and 16 <= len(out_ids) <= 512:
            reqs.append((in_ids, len(out_ids)))
            if len(reqs) >= n_req:
                break
    in_lens = [len(x[0]) for x in reqs]
    out_lens = [x[1] for x in reqs]
    print(
        f"  Loaded {len(reqs)} real ShareGPT requests: "
        f"in_len median={np.median(in_lens):.0f} (mean={np.mean(in_lens):.0f}), "
        f"out_len median={np.median(out_lens):.0f} (mean={np.mean(out_lens):.0f})"
    )
    return reqs


def build_variable_requests(n_req: int, seed: int = 42):
    """Exact Paper Sec. 4.1 Variable workload: input ~ U(512, 2048), output = 256."""
    rng = np.random.default_rng(seed)
    reqs = []
    for _ in range(n_req):
        in_len = int(rng.integers(512, 2049))
        input_ids = rng.integers(1000, 30000, size=in_len).tolist()
        reqs.append((input_ids, 256))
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
    req_avg_itl = (total_ms - (ttft or 0.0)) / max(1, prev_tokens - 1)
    return {
        "ttft_ms": ttft or total_ms,
        "req_avg_itl_ms": req_avg_itl,
        "token_itls_ms": itls,
        "out_tokens": prev_tokens,
        "total_ms": total_ms,
    }


async def warmup_server():
    rng = np.random.default_rng(7)
    timeout = aiohttp.ClientTimeout(total=600)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        t0 = time.perf_counter()
        for wlen in [128, 512, 1536]:
            ids = rng.integers(1000, 30000, size=wlen).tolist()
            await send_one(session, ids, 32)
        burst = [send_one(session, rng.integers(1000, 30000, size=512).tolist(), 24) for _ in range(8)]
        await asyncio.gather(*burst)
        warm_s = time.perf_counter() - t0
        print(f"    [Warmup  ] completed in {warm_s:.2f}s")
        return round(warm_s, 2)


async def run_workload(name: str, reqs: list, req_rate: float):
    rng = np.random.default_rng(123)
    inter_arrivals = rng.exponential(1.0 / req_rate, size=len(reqs))

    timeout = aiohttp.ClientTimeout(total=900)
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
        "n_requests": len(reqs),
        "req_rate": req_rate,
        "median_ttft_ms": round(float(np.median(ttfts)), 2),
        "p99_ttft_ms": round(float(np.percentile(ttfts, 99)), 2),
        "median_itl_ms": round(float(np.median(all_itls)) if all_itls else float(np.median(req_itls)), 2),
        "median_req_itl_ms": round(float(np.median(req_itls)), 2),
        "mean_req_itl_ms": round(float(np.mean(req_itls)), 2),
        "output_tok_per_s": round(total_out_toks / elapsed_s, 1),
        "elapsed_s": round(elapsed_s, 2),
    }
    print(
        f"    [{name:8s}] Median ITL={summary['median_itl_ms']:6.2f} ms (req-med {summary['median_req_itl_ms']:5.2f} ms) | "
        f"Median TTFT={summary['median_ttft_ms']:6.2f} ms (P99 {summary['p99_ttft_ms']:6.2f} ms) | "
        f"Throughput={summary['output_tok_per_s']:6.1f} tok/s"
    )
    return summary


def bench_backend(backend: str, sharegpt_reqs: list, var_reqs: list) -> dict:
    print(f"\n=== Launching SGLang v0.3.4 (model={MODEL}, tp={TP_SIZE}, backend={backend}) ===")
    cmd = [
        "/usr/bin/python3", "-m", "sglang.launch_server",
        "--model-path", MODEL,
        "--tp-size", str(TP_SIZE),
        "--attention-backend", backend,
        "--port", str(PORT),
        "--host", "127.0.0.1",
        "--dtype", "float16",
        "--mem-fraction-static", "0.85",
        "--log-level", "warning",
    ]
    log_path = f"/tmp/sglang_{backend}.log"
    log_file = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    try:
        wait_for_server(proc, timeout_s=600)
        print(f"  Server ({backend}) healthy!")
        warm_s = asyncio.run(warmup_server())
        w_share = asyncio.run(run_workload("ShareGPT", sharegpt_reqs, RATE_SHAREGPT))
        w_var = asyncio.run(run_workload("Variable", var_reqs, RATE_VARIABLE))
        return {"warmup_s": warm_s, "ShareGPT": w_share, "Variable": w_var}
    except Exception as e:
        log_file.flush()
        print(f"ERROR in backend={backend}: {e}")
        print(open(log_path).read()[-4000:])
        raise
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=20)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        log_file.close()
        time.sleep(5.0)


def main():
    import torch, triton, flashinfer
    props = torch.cuda.get_device_properties(0)
    t0 = time.time()
    print(f"Env: {TP_SIZE}x {props.name} | torch={torch.__version__} | triton={triton.__version__} | flashinfer={flashinfer.__version__} | cuda={torch.version.cuda}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    sharegpt_reqs = load_real_sharegpt_requests(tokenizer, N_SHAREGPT, seed=42)
    var_reqs = build_variable_requests(N_VARIABLE, seed=42)

    res = {
        "env": {
            "gpu_name": props.name,
            "num_gpus": TP_SIZE,
            "model": MODEL,
            "dtype": "float16",
            "sglang_version": "0.3.4",
            "torch_version": torch.__version__,
            "triton_version": triton.__version__,
            "flashinfer_version": flashinfer.__version__,
            "cuda_version": torch.version.cuda,
            "dataset_sharegpt": "anon8231489123/ShareGPT_Vicuna_unfiltered",
        },
        "triton": bench_backend("triton", sharegpt_reqs, var_reqs),
        "flashinfer": bench_backend("flashinfer", sharegpt_reqs, var_reqs),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"\nDONE ({MODEL}) IN {res['elapsed_sec']}s")
    with open("/tmp/fig7_out.json", "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
'''


def _run_e2e_impl(model: str, tp_size: int, n_sharegpt: int, rate_sharegpt: float, n_var: int, rate_var: float) -> dict:
    import os
    import subprocess

    script_path = Path("/tmp/bench_fig7.py")
    script_path.write_text(E2E_SCRIPT, encoding="utf-8")
    env = os.environ.copy()
    env.update({
        "BENCH_MODEL": model,
        "BENCH_TP_SIZE": str(tp_size),
        "BENCH_N_SHAREGPT": str(n_sharegpt),
        "BENCH_RATE_SHAREGPT": str(rate_sharegpt),
        "BENCH_N_VARIABLE": str(n_var),
        "BENCH_RATE_VARIABLE": str(rate_var),
    })
    proc = subprocess.run(
        ["/usr/bin/python3", str(script_path)],
        text=True,
        capture_output=True,
        env=env,
    )
    print(proc.stdout)
    if proc.returncode != 0:
        print("STDERR:\n", proc.stderr[-4000:])
        raise RuntimeError(f"Fig 7 ({model}) failed with exit code {proc.returncode}")
    hf_vol.commit()
    return json.loads(Path("/tmp/fig7_out.json").read_text(encoding="utf-8"))


@app.function(
    gpu="H100",
    image=image,
    volumes={"/root/.cache/huggingface": hf_vol},
    timeout=1200,
)
def run_8b() -> dict:
    return _run_e2e_impl(
        model="NousResearch/Meta-Llama-3.1-8B-Instruct",
        tp_size=1,
        n_sharegpt=120,
        rate_sharegpt=12.0,
        n_var=96,
        rate_var=8.0,
    )


@app.function(
    gpu="H100:4",
    image=image,
    volumes={"/root/.cache/huggingface": hf_vol},
    timeout=1800,
)
def run_70b() -> dict:
    return _run_e2e_impl(
        model="NousResearch/Meta-Llama-3.1-70B-Instruct",
        tp_size=4,
        n_sharegpt=64,
        rate_sharegpt=5.0,
        n_var=48,
        rate_var=3.5,
    )


@app.local_entrypoint()
def main():
    out_dir = (Path(__file__).resolve().parent / "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "fig7_paper_env.json"

    h_8b = run_8b.spawn()
    h_70b = run_70b.spawn()

    res_all = {}
    res_8b = h_8b.get()
    res_all["llama3_8b_1xh100"] = res_8b
    out_path.write_text(json.dumps(res_all, indent=2), encoding="utf-8")
    print(f"Saved 8B results to {out_path.resolve()}")

    try:
        res_70b = h_70b.get()
        res_all["llama3_70b_4xh100"] = res_70b
        out_path.write_text(json.dumps(res_all, indent=2), encoding="utf-8")
        print(f"Saved 8B + 70B results to {out_path.resolve()}")
    except Exception as e:
        print(f"WARNING: 70B (4xH100) failed: {e}")
        res_all["llama3_70b_4xh100_error"] = str(e)
        out_path.write_text(json.dumps(res_all, indent=2), encoding="utf-8")
