"""Exact reproduction of Paper Table 5 & Idea 2 Composable Formats on H100 80GB HBM3:
  - Prefix submatrix (Br = BS, Bc = 16) via BatchPrefillWithPagedKVCacheWrapper (Split-K across all 132 SMs) -> (O1, LSE1)
  - Suffix submatrix (Br = 1, Bc = 16)  via BatchDecodeWithPagedKVCacheWrapper -> (O2, LSE2)
  - Exact merge via flashinfer.merge_state(O1, LSE1, O2, LSE2) (the ⊕ operator from Sec 2.2!)
  - Baseline: Single Format BatchDecodeWithPagedKVCacheWrapper over prefix + suffix

Runs in ~35 seconds on Modal H100 and updates results/composable_results.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("flashinfer-composable-repro")

image = modal.Image.from_registry(
    "lmsysorg/sglang:v0.4.7.post1-cu124",
    add_python="3.11",
)

SCRIPT = r'''
import json
import os
import time
import numpy as np
import torch
import flashinfer

os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
torch.manual_seed(42)

device = torch.device("cuda:0")
l2_flush_buf = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.int32, device=device)
ws_pre = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device)
ws_suf = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
ws_single = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device)


def bench_ms(fn, warmup: int = 8, iters: int = 35, flush_l2: bool = True) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        if flush_l2:
            l2_flush_buf.zero_()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    return float(np.median(times))


def bench_composable(bs: int, prefix_len: int, suffix_len: int, num_qo_heads: int, num_kv_heads: int, verify: bool = False):
    head_dim = 128
    page_size = 16
    prefix_pages = prefix_len // page_size
    suffix_pages = suffix_len // page_size
    total_pages = prefix_pages + bs * suffix_pages

    # Unified KV pool (ZERO data movement between single and composable!)
    k_cache = torch.randn(total_pages, page_size, num_kv_heads, head_dim, dtype=torch.float16, device=device)
    v_cache = torch.randn(total_pages, page_size, num_kv_heads, head_dim, dtype=torch.float16, device=device)
    q = torch.randn(bs, num_qo_heads, head_dim, dtype=torch.float16, device=device)
    use_tc = (num_qo_heads // num_kv_heads) >= 4

    # 1) Single Format baseline: every request reads shared prefix + unique suffix independently
    s_indptr = [0]
    s_indices = []
    for i in range(bs):
        s_indices.extend(range(0, prefix_pages))
        base = prefix_pages + i * suffix_pages
        s_indices.extend(range(base, base + suffix_pages))
        s_indptr.append(len(s_indices))
    s_indptr_t = torch.tensor(s_indptr, dtype=torch.int32, device=device)
    s_indices_t = torch.tensor(s_indices, dtype=torch.int32, device=device)
    s_last = torch.full((bs,), page_size, dtype=torch.int32, device=device)

    w_single = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws_single, kv_layout="NHD", use_tensor_cores=use_tc)
    w_single.plan(
        s_indptr_t, s_indices_t, s_last,
        num_qo_heads, num_kv_heads, head_dim, page_size=page_size,
        q_data_type=torch.float16, kv_data_type=torch.float16,
    )
    ms_single = bench_ms(lambda: w_single.run(q, (k_cache, v_cache)))

    # 2) Composable Format (Exact Paper Fig. 3):
    #    - Prefix block (Br = bs, Bc = 16): 1 grouped query of length bs reading shared prefix 1x into SMEM!
    #    - Suffix block (Br = 1,  Bc = 16): bs decode queries reading only their unique suffix!
    #    - Exact merge via flashinfer.merge_state(o1, lse1, o2, lse2) (the ⊕ operator!)
    qo_pre_indptr = torch.tensor([0, bs], dtype=torch.int32, device=device)
    kv_pre_indptr = torch.tensor([0, prefix_pages], dtype=torch.int32, device=device)
    kv_pre_indices = torch.arange(0, prefix_pages, dtype=torch.int32, device=device)
    kv_pre_last = torch.tensor([page_size], dtype=torch.int32, device=device)

    w_pre = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws_pre, kv_layout="NHD", backend="fa2")
    w_pre.plan(
        qo_pre_indptr, kv_pre_indptr, kv_pre_indices, kv_pre_last,
        num_qo_heads, num_kv_heads, head_dim, page_size=page_size,
        causal=False, q_data_type=torch.float16, kv_data_type=torch.float16,
    )

    kv_suf_indptr = torch.arange(0, bs + 1, dtype=torch.int32, device=device) * suffix_pages
    kv_suf_indices = torch.arange(prefix_pages, total_pages, dtype=torch.int32, device=device)
    kv_suf_last = torch.full((bs,), page_size, dtype=torch.int32, device=device)

    w_suf = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws_suf, kv_layout="NHD", use_tensor_cores=use_tc)
    w_suf.plan(
        kv_suf_indptr, kv_suf_indices, kv_suf_last,
        num_qo_heads, num_kv_heads, head_dim, page_size=page_size,
        q_data_type=torch.float16, kv_data_type=torch.float16,
    )

    def run_comp():
        o1, lse1 = w_pre.run(q, (k_cache, v_cache), return_lse=True)
        o2, lse2 = w_suf.run(q, (k_cache, v_cache), return_lse=True)
        o_all, _ = flashinfer.merge_state(o1, lse1, o2, lse2)
        return o_all

    ms_comp = bench_ms(run_comp)

    max_err = None
    if verify:
        o_s = w_single.run(q, (k_cache, v_cache))
        o_c = run_comp()
        max_err = float((o_s - o_c).abs().max().item())

    return {
        "single_us": round(ms_single * 1e3, 2),
        "composable_us": round(ms_comp * 1e3, 2),
        "speedup": round(ms_single / ms_comp, 2),
        "max_abs_err": round(max_err, 5) if max_err is not None else None,
    }


def main():
    t0 = time.time()
    out = {"table5_mha": {}, "table5_gqa4": {}, "parallel_n_sweep_mha": {}, "parallel_n_sweep_gqa4": {}}

    print("=== Table 5 Exact (MHA H_qo=32, H_kv=32, suffix=128) ===")
    for bs in [16, 64]:
        out["table5_mha"][str(bs)] = {}
        for plen in [1024, 8192, 32768]:
            r = bench_composable(bs, plen, 128, 32, 32, verify=(plen == 1024))
            out["table5_mha"][str(bs)][str(plen)] = r
            print(f"  MHA BS={bs:2d} prefix={plen:5d}: Single={r['single_us']:7.1f} us | Composable={r['composable_us']:6.1f} us | Speedup={r['speedup']:5.2f}x (err={r['max_abs_err']})")

    print("\n=== Table 5 (Llama-3.1-8B GQA-4 H_qo=32, H_kv=8, suffix=128) ===")
    for bs in [16, 64]:
        out["table5_gqa4"][str(bs)] = {}
        for plen in [1024, 8192, 32768]:
            r = bench_composable(bs, plen, 128, 32, 8, verify=(plen == 1024))
            out["table5_gqa4"][str(bs)][str(plen)] = r
            print(f"  GQA4 BS={bs:2d} prefix={plen:5d}: Single={r['single_us']:7.1f} us | Composable={r['composable_us']:6.1f} us | Speedup={r['speedup']:5.2f}x (err={r['max_abs_err']})")

    print("\n=== Parallel Degree Sweep n = 1..64 (prefix=8192, suffix=128, MHA & GQA-4) ===")
    for n in [1, 2, 4, 8, 16, 32, 64]:
        rm = bench_composable(n, 8192, 128, 32, 32)
        rg = bench_composable(n, 8192, 128, 32, 8)
        out["parallel_n_sweep_mha"][str(n)] = rm
        out["parallel_n_sweep_gqa4"][str(n)] = rg
        print(f"  n={n:2d} | MHA: {rm['single_us']:7.1f} -> {rm['composable_us']:6.1f} us ({rm['speedup']:5.2f}x) | GQA4: {rg['single_us']:7.1f} -> {rg['composable_us']:6.1f} us ({rg['speedup']:5.2f}x)")

    out["elapsed_sec"] = round(time.time() - t0, 1)
    print(f"\nDONE IN {out['elapsed_sec']}s")
    with open("/tmp/composable_results.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
'''


@app.function(gpu="H100", image=image, timeout=300)
def run_composable() -> dict:
    import subprocess
    p = Path("/tmp/bench_comp.py")
    p.write_text(SCRIPT, encoding="utf-8")
    proc = subprocess.run(["/usr/bin/python3", str(p)], text=True, capture_output=True)
    print(proc.stdout)
    if proc.returncode != 0:
        print("STDERR:\n", proc.stderr)
        raise RuntimeError(f"Failed with exit code {proc.returncode}")
    return json.loads(Path("/tmp/composable_results.json").read_text(encoding="utf-8"))


@app.local_entrypoint()
def main():
    res = run_composable.remote()
    out_path = (Path(__file__).resolve().parent / "results" / "composable_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved to {out_path.resolve()}")
