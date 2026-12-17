"""Reproduce FlashInfer kernel-level benchmarks (Figs. 8, 9, Table 5 / Fig. 10, and Fig. 12)
on an NVIDIA H100 80GB HBM3 GPU via Modal.

Runs in ~2-3 minutes (~$0.20 of free Modal credits) and saves all raw measurements
to results/kernel_results.json.

Usage:
    modal run run_kernel_benchmarks.py
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("flashinfer-kernel-repro")

image = modal.Image.from_registry(
    "lmsysorg/sglang:v0.4.7.post1-cu124",
    add_python="3.11",
)

BENCH_SCRIPT = r'''
import json
import math
import os
import time
import numpy as np
import torch
import triton
import triton.language as tl
import flashinfer
from sgl_kernel.flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"

torch.manual_seed(42)
np.random.seed(42)


@triton.jit
def _rope_half_kernel(
    x_ptr, out_ptr, cos_ptr, sin_ptr,
    n_tokens, n_heads, head_dim: tl.constexpr, half_dim: tl.constexpr,
):
    """Minimal optimal unfused RoPE kernel: 1 HBM read + 1 HBM write (no PyTorch temp allocs)."""
    pid = tl.program_id(0)
    tok_id = pid // n_heads
    head_id = pid % n_heads
    offs = tl.arange(0, half_dim)
    base = (tok_id * n_heads + head_id) * head_dim
    x1 = tl.load(x_ptr + base + offs).to(tl.float32)
    x2 = tl.load(x_ptr + base + half_dim + offs).to(tl.float32)
    c = tl.load(cos_ptr + tok_id * half_dim + offs).to(tl.float32)
    s = tl.load(sin_ptr + tok_id * half_dim + offs).to(tl.float32)
    o1 = x1 * c - x2 * s
    o2 = x2 * c + x1 * s
    tl.store(out_ptr + base + offs, o1.to(tl.float16))
    tl.store(out_ptr + base + half_dim + offs, o2.to(tl.float16))


def apply_triton_rope(x: torch.Tensor, out: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    n_tok, n_heads, head_dim = x.shape
    _rope_half_kernel[(n_tok * n_heads,)](
        x, out, cos, sin, n_tok, n_heads, head_dim=head_dim, half_dim=head_dim // 2
    )
    return out

device = torch.device("cuda:0")
props = torch.cuda.get_device_properties(0)
H100_PEAK_BW_TBS = 3.35   # H100 80GB SXM5 HBM3 theoretical peak (TB/s)
H100_PEAK_FP16_TF = 989.0 # H100 FP16 Tensor Core dense peak (TFLOPs/s)

# L2 cache flush buffer (128 MB > H100 50 MB L2) for accurate HBM timing
l2_flush_buf = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.int32, device=device)
workspace_buf = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device)


def bench_ms(fn, warmup: int = 10, iters: int = 40, flush_l2: bool = True) -> float:
    """Measure median GPU kernel time in milliseconds using CUDA events."""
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


def measure_empirical_bw_tbs() -> float:
    """Quick 256 MB device-to-device copy microbenchmark to measure empirical HBM BW."""
    n_elems = 256 * 1024 * 1024 // 2  # 256 MB in fp16
    a = torch.empty(n_elems, dtype=torch.float16, device=device)
    b = torch.empty(n_elems, dtype=torch.float16, device=device)
    ms = bench_ms(lambda: b.copy_(a), warmup=5, iters=25, flush_l2=False)
    # 256 MB read + 256 MB write = 512 MB moved
    return (2 * 256 * 1024 * 1024) / (ms * 1e-3) / 1e12


def make_distributions(bs: int = 16) -> dict[str, list[int]]:
    rng = np.random.default_rng(42)
    # Constant: all 1024 (Paper Sec 4.2)
    const_lens = [1024] * bs
    # Uniform: U(512, 1024) as in Paper Sec 4.2
    unif_lens = [int(x) for x in np.linspace(512, 1024, bs)]
    # Skewed: Zipf-like distribution with mean ~1024 (one long straggler + many short)
    raw = rng.zipf(1.5, size=bs).astype(np.float64)
    raw = np.clip(raw, 1, 64)
    scaled = raw / raw.mean() * 1024.0
    skew_lens = [max(64, int(round(x / 16) * 16)) for x in scaled]
    # Ensure strong skew similar to Zipf mean ~1024
    skew_lens.sort(reverse=True)
    return {"Constant": const_lens, "Uniform": unif_lens, "Skewed": skew_lens}


# ==============================================================================
# 1. Paper Fig. 8: Input Dynamism (Decode BW Util & Prefill FLOPs Util)
# ==============================================================================
def run_fig8():
    print("\n=== Running Fig. 8: Input Dynamism ===")
    bs = 16
    head_dim = 128
    num_qo_heads = 32
    dists = make_distributions(bs)
    print("Distributions:", dists)

    decode_res = {}
    for gqa_name, num_kv_heads in [("MHA", 32), ("GQA-4", 8), ("GQA-8", 4)]:
        decode_res[gqa_name] = {}
        use_tc = (num_qo_heads // num_kv_heads) >= 4
        for dist_name, lens in dists.items():
            total_kv = sum(lens)
            max_kv = max(lens)
            # Allocate paged KV (page_size=1) for FlashInfer
            k_paged = torch.randn(total_kv, 1, num_kv_heads, head_dim, dtype=torch.float16, device=device)
            v_paged = torch.randn(total_kv, 1, num_kv_heads, head_dim, dtype=torch.float16, device=device)
            q_fi = torch.randn(bs, num_qo_heads, head_dim, dtype=torch.float16, device=device)

            kv_indptr = torch.tensor([0] + list(np.cumsum(lens)), dtype=torch.int32, device=device)
            kv_indices = torch.arange(total_kv, dtype=torch.int32, device=device)
            kv_last_page_len = torch.ones(bs, dtype=torch.int32, device=device)

            fi_dec = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                workspace_buf, kv_layout="NHD", use_tensor_cores=use_tc
            )
            fi_dec.plan(
                kv_indptr, kv_indices, kv_last_page_len,
                num_qo_heads, num_kv_heads, head_dim, page_size=1,
                q_data_type=torch.float16, kv_data_type=torch.float16,
            )
            ms_fi = bench_ms(lambda: fi_dec.run(q_fi, (k_paged, v_paged)))

            # FlashAttention decode baseline (padded cache_seqlens)
            k_fa = torch.randn(bs, max_kv, num_kv_heads, head_dim, dtype=torch.float16, device=device)
            v_fa = torch.randn(bs, max_kv, num_kv_heads, head_dim, dtype=torch.float16, device=device)
            q_fa = q_fi.unsqueeze(1).contiguous()  # (bs, 1, H_qo, D)
            seqlens_t = torch.tensor(lens, dtype=torch.int32, device=device)
            ms_fa = bench_ms(
                lambda: flash_attn_with_kvcache(
                    q_fa, k_fa, v_fa, cache_seqlens=seqlens_t, causal=True, num_splits=0
                )
            )

            # Theoretical bytes moved (K+V for total_kv tokens + Q+O for bs queries, FP16=2B)
            bytes_moved = (total_kv * 2 * num_kv_heads * head_dim + bs * 2 * num_qo_heads * head_dim) * 2
            bw_fi_pct = (bytes_moved / (ms_fi * 1e-3) / 1e12) / H100_PEAK_BW_TBS * 100.0
            bw_fa_pct = (bytes_moved / (ms_fa * 1e-3) / 1e12) / H100_PEAK_BW_TBS * 100.0
            decode_res[gqa_name][dist_name] = {
                "fi_ms": round(ms_fi, 4),
                "fa_ms": round(ms_fa, 4),
                "fi_bw_pct": round(bw_fi_pct, 1),
                "fa_bw_pct": round(bw_fa_pct, 1),
            }
            print(f"  Decode {gqa_name:5s} {dist_name:8s}: FI={bw_fi_pct:5.1f}% ({ms_fi*1e3:6.1f} us) | FA={bw_fa_pct:5.1f}% ({ms_fa*1e3:6.1f} us)")

    # Prefill (MHA H_qo=H_kv=32, causal=True)
    prefill_res = {}
    for dist_name, lens in dists.items():
        total_tok = sum(lens)
        max_len = max(lens)
        q = torch.randn(total_tok, num_qo_heads, head_dim, dtype=torch.float16, device=device)
        k = torch.randn(total_tok, num_qo_heads, head_dim, dtype=torch.float16, device=device)
        v = torch.randn(total_tok, num_qo_heads, head_dim, dtype=torch.float16, device=device)
        indptr = torch.tensor([0] + list(np.cumsum(lens)), dtype=torch.int32, device=device)

        fi_pre = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace_buf, kv_layout="NHD", backend="fa3")
        fi_pre.plan(
            indptr, indptr, num_qo_heads, num_qo_heads, head_dim,
            causal=True, q_data_type=torch.float16, kv_data_type=torch.float16,
        )
        ms_fi = bench_ms(lambda: fi_pre.run(q, k, v), flush_l2=False)

        ms_fa = bench_ms(
            lambda: flash_attn_varlen_func(q, k, v, indptr, indptr, max_len, max_len, causal=True),
            flush_l2=False,
        )

        # Causal attention FLOPs: sum_i (2 * L_i^2 * H * D)  [4*L^2*H*D / 2 for causal]
        total_flops = sum(2.0 * (L ** 2) * num_qo_heads * head_dim for L in lens)
        tf_fi = total_flops / (ms_fi * 1e-3) / 1e12
        tf_fa = total_flops / (ms_fa * 1e-3) / 1e12
        prefill_res[dist_name] = {
            "fi_ms": round(ms_fi, 4),
            "fa_ms": round(ms_fa, 4),
            "fi_tflops": round(tf_fi, 1),
            "fa_tflops": round(tf_fa, 1),
            "fi_flops_pct": round(tf_fi / H100_PEAK_FP16_TF * 100.0, 1),
            "fa_flops_pct": round(tf_fa / H100_PEAK_FP16_TF * 100.0, 1),
        }
        print(f"  Prefill MHA   {dist_name:8s}: FI={prefill_res[dist_name]['fi_flops_pct']:5.1f}% ({tf_fi:5.1f} TF/s) | FA={prefill_res[dist_name]['fa_flops_pct']:5.1f}% ({tf_fa:5.1f} TF/s)")

    return {"distributions": dists, "decode": decode_res, "prefill": prefill_res}


# ==============================================================================
# 2. Paper Fig. 9 (Bottom): Customizability — Fused RoPE vs. Unfused RoPE (Streaming-LLM)
# ==============================================================================
def run_fig9_custom_rope():
    print("\n=== Running Fig. 9: Fused RoPE vs Unfused RoPE (Streaming-LLM Kernel) ===")
    bs = 16
    head_dim = 128
    num_qo_heads = 32
    res = {}

    for seq_len in [255, 2000]:
        res[str(seq_len)] = {}
        for mode_name, num_kv_heads in [("MHA", 32), ("GQA-4", 8)]:
            use_tc = (num_qo_heads // num_kv_heads) >= 4
            total_kv = bs * seq_len
            q = torch.randn(bs, num_qo_heads, head_dim, dtype=torch.float16, device=device)
            k_paged = torch.randn(total_kv, 1, num_kv_heads, head_dim, dtype=torch.float16, device=device)
            v_paged = torch.randn(total_kv, 1, num_kv_heads, head_dim, dtype=torch.float16, device=device)

            kv_indptr = torch.arange(0, bs + 1, dtype=torch.int32, device=device) * seq_len
            kv_indices = torch.arange(total_kv, dtype=torch.int32, device=device)
            kv_last_page_len = torch.ones(bs, dtype=torch.int32, device=device)

            # 1) FlashInfer FUSED RoPE (pos_encoding_mode="ROPE_LLAMA")
            fi_fused = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                workspace_buf, kv_layout="NHD", use_tensor_cores=use_tc
            )
            fi_fused.plan(
                kv_indptr, kv_indices, kv_last_page_len,
                num_qo_heads, num_kv_heads, head_dim, page_size=1,
                pos_encoding_mode="ROPE_LLAMA",
                q_data_type=torch.float16, kv_data_type=torch.float16,
            )
            ms_fused = bench_ms(lambda: fi_fused.run(q, (k_paged, v_paged)))

            # 2) Unfused RoPE (optimal Triton RoPE kernel on q + all Streaming-LLM cache keys -> HBM -> Attention)
            # In Streaming-LLM, relative positions shift every step so keys must be rotated before attention!
            k_flat = torch.randn(total_kv, num_kv_heads, head_dim, dtype=torch.float16, device=device)
            k_rot = torch.empty_like(k_flat)
            q_rot = torch.empty_like(q)
            v_fa = torch.randn(bs, seq_len, num_kv_heads, head_dim, dtype=torch.float16, device=device)

            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
            k_pos = torch.arange(seq_len, device=device, dtype=torch.float32).repeat(bs)
            q_pos = torch.full((bs,), float(seq_len), device=device, dtype=torch.float32)
            k_angles = torch.outer(k_pos, inv_freq)
            q_angles = torch.outer(q_pos, inv_freq)
            k_cos, k_sin = k_angles.cos().to(torch.float16).contiguous(), k_angles.sin().to(torch.float16).contiguous()
            q_cos, q_sin = q_angles.cos().to(torch.float16).contiguous(), q_angles.sin().to(torch.float16).contiguous()
            seqlens_t = torch.full((bs,), seq_len, dtype=torch.int32, device=device)

            # Optimal Unfused RoPE (Triton) + FlashAttention
            def run_unfused_fa():
                apply_triton_rope(q, q_rot, q_cos, q_sin)
                apply_triton_rope(k_flat, k_rot, k_cos, k_sin)
                return flash_attn_with_kvcache(
                    q_rot.unsqueeze(1), k_rot.view(bs, seq_len, num_kv_heads, head_dim), v_fa,
                    cache_seqlens=seqlens_t, causal=True,
                )

            ms_unfused_fa = bench_ms(run_unfused_fa)

            # Optimal Unfused RoPE (Triton) + FlashInfer NONE attention (pure fusion ablation!)
            fi_none = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                workspace_buf, kv_layout="NHD", use_tensor_cores=use_tc
            )
            fi_none.plan(
                kv_indptr, kv_indices, kv_last_page_len,
                num_qo_heads, num_kv_heads, head_dim, page_size=1,
                pos_encoding_mode="NONE",
                q_data_type=torch.float16, kv_data_type=torch.float16,
            )

            def run_unfused_fi():
                apply_triton_rope(q, q_rot, q_cos, q_sin)
                apply_triton_rope(k_flat, k_rot, k_cos, k_sin)
                return fi_none.run(q_rot, (k_rot.view(total_kv, 1, num_kv_heads, head_dim), v_paged))

            ms_unfused_fi = bench_ms(run_unfused_fi)

            # Effective attention bytes (minimum theoretical bytes of reading K,V + Q,O once)
            eff_bytes = (total_kv * 2 * num_kv_heads * head_dim + bs * 2 * num_qo_heads * head_dim) * 2
            bw_fused = (eff_bytes / (ms_fused * 1e-3) / 1e12) / H100_PEAK_BW_TBS * 100.0
            bw_unfused_fa = (eff_bytes / (ms_unfused_fa * 1e-3) / 1e12) / H100_PEAK_BW_TBS * 100.0
            bw_unfused_fi = (eff_bytes / (ms_unfused_fi * 1e-3) / 1e12) / H100_PEAK_BW_TBS * 100.0

            res[str(seq_len)][mode_name] = {
                "fused_us": round(ms_fused * 1e3, 2),
                "unfused_fa_us": round(ms_unfused_fa * 1e3, 2),
                "unfused_fi_us": round(ms_unfused_fi * 1e3, 2),
                "fused_bw_pct": round(bw_fused, 1),
                "unfused_fa_bw_pct": round(bw_unfused_fa, 1),
                "unfused_fi_bw_pct": round(bw_unfused_fi, 1),
                "speedup_vs_fa": round(ms_unfused_fa / ms_fused, 2),
            }
            print(
                f"  seq={seq_len:4d} {mode_name:5s}: Fused={bw_fused:5.1f}% ({ms_fused*1e3:6.1f} us) | "
                f"Unfused FA={bw_unfused_fa:5.1f}% ({ms_unfused_fa*1e3:6.1f} us) | Speedup={ms_unfused_fa/ms_fused:.2f}x"
            )
    return res


# ==============================================================================
# 3. Paper Table 5 & Idea 2: Composable Formats (MultiLevelCascadeAttentionWrapper)
# ==============================================================================
def run_composable_shared_prefix():
    print("\n=== Running Idea 2 / Table 5: Composable Shared-Prefix Formats ===")
    num_qo_heads = 32
    num_kv_heads = 8   # Llama-3.1-8B GQA-4
    head_dim = 128
    page_size = 16
    suffix_len = 128

    def bench_one(bs: int, prefix_len: int, verify: bool = False):
        prefix_pages = prefix_len // page_size
        suffix_pages = suffix_len // page_size
        total_pages = prefix_pages + bs * suffix_pages

        # Single unified 5D KV pool: [total_pages, 2, page_size, H_kv, D] (ZERO KV copy!)
        kv_data = torch.randn(total_pages, 2, page_size, num_kv_heads, head_dim, dtype=torch.float16, device=device)
        q = torch.randn(bs, num_qo_heads, head_dim, dtype=torch.float16, device=device)

        # --- Baseline: Single Format (each request reads shared prefix + its unique suffix) ---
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

        single_wrap = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            workspace_buf, kv_layout="NHD", use_tensor_cores=True
        )
        single_wrap.plan(
            s_indptr_t, s_indices_t, s_last,
            num_qo_heads, num_kv_heads, head_dim, page_size=page_size,
            q_data_type=torch.float16, kv_data_type=torch.float16,
        )
        ms_single = bench_ms(lambda: single_wrap.run(q, kv_data))

        # --- Composable Format (2-level Cascade: Level 0 = shared prefix (bs, 1), Level 1 = unique suffix (1, 1)) ---
        qo_indptr_arr = [
            torch.tensor([0, bs], dtype=torch.int32, device=device),
            torch.arange(0, bs + 1, dtype=torch.int32, device=device),
        ]
        kv_indptr_arr = [
            torch.tensor([0, prefix_pages], dtype=torch.int32, device=device),
            torch.arange(0, bs + 1, dtype=torch.int32, device=device) * suffix_pages,
        ]
        kv_indices_arr = [
            torch.arange(0, prefix_pages, dtype=torch.int32, device=device),
            torch.arange(prefix_pages, total_pages, dtype=torch.int32, device=device),
        ]
        kv_last_arr = [
            torch.tensor([page_size], dtype=torch.int32, device=device),
            torch.full((bs,), page_size, dtype=torch.int32, device=device),
        ]

        casc_wrap = flashinfer.MultiLevelCascadeAttentionWrapper(2, workspace_buf, kv_layout="NHD")
        casc_wrap.plan(
            qo_indptr_arr, kv_indptr_arr, kv_indices_arr, kv_last_arr,
            num_qo_heads, num_kv_heads, head_dim, page_size=page_size,
            causal=False, q_data_type=torch.float16,
        )
        ms_comp = bench_ms(lambda: casc_wrap.run(q, kv_data))

        max_err = None
        if verify:
            o_s = single_wrap.run(q, kv_data)
            o_c = casc_wrap.run(q, kv_data)
            max_err = float((o_s - o_c).abs().max().item())

        return {
            "single_us": round(ms_single * 1e3, 2),
            "composable_us": round(ms_comp * 1e3, 2),
            "speedup": round(ms_single / ms_comp, 2),
            "max_abs_err": round(max_err, 5) if max_err is not None else None,
        }

    # Part A: Exact Paper Table 5 grid (prefix = 1024, 8192, 32768; BS = 16, 64)
    table5 = {}
    for bs in [16, 64]:
        table5[str(bs)] = {}
        for plen in [1024, 8192, 32768]:
            r = bench_one(bs, plen, verify=(plen == 1024))
            table5[str(bs)][str(plen)] = r
            print(
                f"  Table5 BS={bs:2d} prefix={plen:5d}: Single={r['single_us']:7.1f} us | "
                f"Composable={r['composable_us']:6.1f} us | Speedup={r['speedup']:5.2f}x"
                + (f" (max_err={r['max_abs_err']})" if r["max_abs_err"] is not None else "")
            )

    # Part B: Parallel degree sweep n = 1, 2, 4, 8, 16, 32, 64 (prefix=8192, suffix=128)
    n_sweep = {}
    for n in [1, 2, 4, 8, 16, 32, 64]:
        r = bench_one(n, 8192, verify=False)
        n_sweep[str(n)] = r
        print(f"  Sweep n={n:2d} (prefix=8192): Single={r['single_us']:7.1f} us | Composable={r['composable_us']:6.1f} us | Speedup={r['speedup']:5.2f}x")

    return {"table5": table5, "parallel_n_sweep": n_sweep}


# ==============================================================================
# 4. Paper Fig. 12 (Bonus Appendix B): Sparse Gather Overhead (Vector-Sparse vs Dense)
# ==============================================================================
def run_fig12_sparse_overhead():
    print("\n=== Running Fig. 12 (Bonus): Sparse Gather Overhead (page_size=1 vs Dense) ===")
    num_qo_heads = 32
    num_kv_heads = 32
    head_dim = 128
    configs = [(32, 1024), (16, 2048), (8, 4096), (4, 8192), (2, 16384), (1, 32768)]
    res = {"configs": [f"({b},{s})" for b, s in configs], "fa2": [], "fa3": [], "decode": []}

    for bs, seq_len in configs:
        total_tok = bs * seq_len
        q_pre = torch.randn(total_tok, num_qo_heads, head_dim, dtype=torch.float16, device=device)
        k_dense = torch.randn(total_tok, num_kv_heads, head_dim, dtype=torch.float16, device=device)
        v_dense = torch.randn(total_tok, num_kv_heads, head_dim, dtype=torch.float16, device=device)

        # Randomly permuted physical page indices (worst-case vector-sparse page_size=1!)
        perm = torch.randperm(total_tok, dtype=torch.int32, device=device)
        k_paged = k_dense.view(total_tok, 1, num_kv_heads, head_dim)
        v_paged = v_dense.view(total_tok, 1, num_kv_heads, head_dim)
        indptr = torch.arange(0, bs + 1, dtype=torch.int32, device=device) * seq_len
        last_page = torch.ones(bs, dtype=torch.int32, device=device)
        flops = bs * 2.0 * (seq_len ** 2) * num_qo_heads * head_dim

        for bname in ["fa2", "fa3"]:
            w_d = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace_buf, kv_layout="NHD", backend=bname)
            w_d.plan(indptr, indptr, num_qo_heads, num_kv_heads, head_dim, causal=True, q_data_type=torch.float16, kv_data_type=torch.float16)
            ms_d = bench_ms(lambda: w_d.run(q_pre, k_dense, v_dense), warmup=6, iters=25, flush_l2=False)

            w_s = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace_buf, kv_layout="NHD", backend=bname)
            w_s.plan(indptr, indptr, perm, last_page, num_qo_heads, num_kv_heads, head_dim, page_size=1, causal=True, q_data_type=torch.float16, kv_data_type=torch.float16)
            ms_s = bench_ms(lambda: w_s.run(q_pre, (k_paged, v_paged)), warmup=6, iters=25, flush_l2=False)

            res[bname].append({
                "dense_tflops": round(flops / (ms_d * 1e-3) / 1e12, 1),
                "sparse_tflops": round(flops / (ms_s * 1e-3) / 1e12, 1),
            })

        # Decode dense (contiguous indices) vs vector-sparse (permuted page_size=1)
        q_dec = torch.randn(bs, num_qo_heads, head_dim, dtype=torch.float16, device=device)
        contig_idx = torch.arange(total_tok, dtype=torch.int32, device=device)
        bytes_dec = (total_tok * 2 * num_kv_heads * head_dim + bs * 2 * num_qo_heads * head_dim) * 2

        wd_d = flashinfer.BatchDecodeWithPagedKVCacheWrapper(workspace_buf, kv_layout="NHD", use_tensor_cores=False)
        wd_d.plan(indptr, contig_idx, last_page, num_qo_heads, num_kv_heads, head_dim, page_size=1, q_data_type=torch.float16, kv_data_type=torch.float16)
        ms_dd = bench_ms(lambda: wd_d.run(q_dec, (k_paged, v_paged)), warmup=6, iters=30, flush_l2=True)

        wd_s = flashinfer.BatchDecodeWithPagedKVCacheWrapper(workspace_buf, kv_layout="NHD", use_tensor_cores=False)
        wd_s.plan(indptr, perm, last_page, num_qo_heads, num_kv_heads, head_dim, page_size=1, q_data_type=torch.float16, kv_data_type=torch.float16)
        ms_ds = bench_ms(lambda: wd_s.run(q_dec, (k_paged, v_paged)), warmup=6, iters=30, flush_l2=True)

        bw_d = (bytes_dec / (ms_dd * 1e-3) / 1e12) / H100_PEAK_BW_TBS * 100.0
        bw_s = (bytes_dec / (ms_ds * 1e-3) / 1e12) / H100_PEAK_BW_TBS * 100.0
        res["decode"].append({"dense_bw_pct": round(bw_d, 1), "sparse_bw_pct": round(bw_s, 1)})
        print(
            f"  ({bs:2d},{seq_len:5d}) FA2={res['fa2'][-1]['sparse_tflops']}/{res['fa2'][-1]['dense_tflops']} TF | "
            f"FA3={res['fa3'][-1]['sparse_tflops']}/{res['fa3'][-1]['dense_tflops']} TF | "
            f"Dec BW={bw_s:.1f}%/{bw_d:.1f}%"
        )

    return res


def main():
    t0 = time.time()
    emp_bw = measure_empirical_bw_tbs()
    print(f"GPU: {props.name} ({props.multi_processor_count} SMs), Empirical copy BW: {emp_bw:.2f} TB/s (Spec: {H100_PEAK_BW_TBS} TB/s)")

    out = {
        "hardware": {
            "gpu_name": props.name,
            "sms": props.multi_processor_count,
            "vram_gb": round(props.total_memory / 1e9, 1),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "flashinfer_version": flashinfer.__version__,
            "spec_peak_bw_tbs": H100_PEAK_BW_TBS,
            "empirical_copy_bw_tbs": round(emp_bw, 2),
            "spec_peak_fp16_tflops": H100_PEAK_FP16_TF,
        },
        "fig8_dynamism": run_fig8(),
        "fig9_custom_rope": run_fig9_custom_rope(),
        "composable_shared_prefix": run_composable_shared_prefix(),
        "fig12_sparse_overhead": run_fig12_sparse_overhead(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"\nALL KERNEL BENCHMARKS COMPLETED IN {out['elapsed_sec']}s")
    with open("/tmp/kernel_results.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
'''


@app.function(gpu="H100", image=image, timeout=600)
def run_all_kernels() -> dict:
    import subprocess

    script_path = Path("/tmp/bench_kernels.py")
    script_path.write_text(BENCH_SCRIPT, encoding="utf-8")
    proc = subprocess.run(
        ["/usr/bin/python3", str(script_path)],
        text=True,
        capture_output=True,
    )
    print(proc.stdout)
    if proc.returncode != 0:
        print("STDERR:\n", proc.stderr)
        raise RuntimeError(f"Kernel benchmark script failed with exit code {proc.returncode}")
    return json.loads(Path("/tmp/kernel_results.json").read_text(encoding="utf-8"))


@app.local_entrypoint()
def main():
    results = run_all_kernels.remote()
    out_dir = (Path(__file__).resolve().parent / "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "kernel_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved kernel benchmark results to {out_path.resolve()}")
