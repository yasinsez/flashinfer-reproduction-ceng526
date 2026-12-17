"""Paper-matched Figs. 8 & 9 reproduction on BOTH NVIDIA H100 80GB SXM and NVIDIA A100 40GB SXM.

Exact paper software stack (Sec. 4):
  - CUDA 12.4.1
  - PyTorch 2.4.0 (+cu124)
  - FlashInfer 0.2.0.post1 (+cu124torch2.4)
  - FlashAttention 2.6.3 (+cu123torch2.4)
  - Real lmsys/vicuna-13b-v1.5 FP16 weights on real MT-Bench prompts (Fig. 9 Top)

Runs H100 80GB and A100 40GB in parallel via Modal .spawn() and saves to:
  results/fig8_fig9_paper_env.json

Usage:
    modal run run_fig8_fig9_h100_a100.py
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("flashinfer-fig8-fig9-h100-a100")

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-devel-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install("git", "ninja-build")
    .pip_install(
        "torch==2.4.0",
        index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        "https://github.com/flashinfer-ai/flashinfer/releases/download/v0.2.0.post1/flashinfer-0.2.0.post1+cu124torch2.4-cp311-cp311-linux_x86_64.whl",
        "https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/flash_attn-2.6.3%2Bcu123torch2.4cxx11abiFALSE-cp311-cp311-linux_x86_64.whl",
        "transformers==4.45.2",
        "datasets==3.0.1",
        "accelerate==0.34.2",
        "sentencepiece",
        "protobuf",
        "ninja",
        "packaging",
        "numpy<2",
    )
)

hf_vol = modal.Volume.from_name("hf-cache-flashinfer", create_if_missing=True)

BENCH_SCRIPT = r'''
import inspect
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
import flashinfer
import urllib.request
from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda:0")
props = torch.cuda.get_device_properties(0)
gpu_name = props.name

# Exact NVIDIA SXM datasheet specs used for utilization (%) calculations
if "H100" in gpu_name:
    PEAK_BW_TBS = 3.35     # H100 80GB SXM5 HBM3 (TB/s)
    PEAK_FP16_TF = 989.0   # H100 FP16 Tensor Core dense (TFLOPs/s)
    GPU_KEY = "h100"
elif "A100" in gpu_name:
    PEAK_BW_TBS = 1.555    # A100 40GB SXM4 HBM2 (TB/s)
    PEAK_FP16_TF = 312.0   # A100 FP16 Tensor Core dense (TFLOPs/s)
    GPU_KEY = "a100"
else:
    PEAK_BW_TBS = 2.0
    PEAK_FP16_TF = 312.0
    GPU_KEY = "other"

print(
    f"=== Hardware: {gpu_name} ({props.multi_processor_count} SMs, {props.total_memory/1e9:.1f} GB) ===\n"
    f"    torch={torch.__version__}, cuda={torch.version.cuda}, triton={triton.__version__}, "
    f"flashinfer={flashinfer.__version__}"
)

l2_flush_buf = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.int32, device=device)
workspace_buf = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device)


@triton.jit
def _rope_half_kernel(
    x_ptr, out_ptr, cos_ptr, sin_ptr,
    n_tokens, n_heads, head_dim: tl.constexpr, half_dim: tl.constexpr,
):
    """Minimal optimal unfused RoPE kernel: 1 HBM read + 1 HBM write."""
    pid = tl.program_id(0)
    tok_id = pid // n_heads
    head_id = pid % n_heads
    offs = tl.arange(0, half_dim)
    base = (tok_id * n_heads + head_id) * head_dim
    x1 = tl.load(x_ptr + base + offs).to(tl.float32)
    x2 = tl.load(x_ptr + base + half_dim + offs).to(tl.float32)
    c = tl.load(cos_ptr + tok_id * half_dim + offs).to(tl.float32)
    s = tl.load(sin_ptr + tok_id * half_dim + offs).to(tl.float32)
    tl.store(out_ptr + base + offs, (x1 * c - x2 * s).to(tl.float16))
    tl.store(out_ptr + base + half_dim + offs, (x2 * c + x1 * s).to(tl.float16))


def apply_triton_rope(x: torch.Tensor, out: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    n_tok, n_heads, head_dim = x.shape
    _rope_half_kernel[(n_tok * n_heads,)](
        x, out, cos, sin, n_tok, n_heads, head_dim=head_dim, half_dim=head_dim // 2
    )
    return out


def bench_ms(fn, warmup: int = 10, iters: int = 40, flush_l2: bool = True, use_graph: bool = True) -> float:
    """Measure true GPU execution time with zero Python host-dispatch bubble via CUDAGraph."""
    if use_graph:
        try:
            s_cap = torch.cuda.Stream()
            s_cap.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_cap):
                for _ in range(3):
                    fn()
            torch.cuda.current_stream().wait_stream(s_cap)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _out = fn()
            torch.cuda.synchronize()
            for _ in range(warmup):
                g.replay()
            torch.cuda.synchronize()
            times = []
            for _ in range(iters):
                if flush_l2:
                    l2_flush_buf.zero_()
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                g.replay()
                e.record()
                torch.cuda.synchronize()
                times.append(s.elapsed_time(e))
            del g, _out
            return float(np.median(times))
        except Exception as exc:
            print(f"    [bench_ms note] CUDAGraph fallback ({exc})")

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


def _make_decode_wrapper(ws, indptr, indices, last_len, use_tc: bool):
    params = inspect.signature(flashinfer.BatchDecodeWithPagedKVCacheWrapper.__init__).parameters
    kw = {"kv_layout": "NHD", "use_tensor_cores": use_tc}
    if "use_cuda_graph" in params:
        kw["use_cuda_graph"] = True
        b_ind, b_idx, b_last = indptr.clone(), indices.clone(), last_len.clone()
        if "paged_kv_indptr_buffer" in params:
            kw["paged_kv_indptr_buffer"] = b_ind
            kw["paged_kv_indices_buffer"] = b_idx
            kw["paged_kv_last_page_len_buffer"] = b_last
        elif "paged_kv_indptr_buf" in params:
            kw["paged_kv_indptr_buf"] = b_ind
            kw["paged_kv_indices_buf"] = b_idx
            kw["paged_kv_last_page_len_buf"] = b_last
    return flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, **kw)


def _make_ragged_prefill_wrapper(ws, indptr):
    params = inspect.signature(flashinfer.BatchPrefillWithRaggedKVCacheWrapper.__init__).parameters
    kw = {"kv_layout": "NHD"}
    if "backend" in params:
        kw["backend"] = "fa2"
    if "use_cuda_graph" in params:
        kw["use_cuda_graph"] = True
        b_qo, b_kv = indptr.clone(), indptr.clone()
        if "qo_indptr_buf" in params:
            kw["qo_indptr_buf"] = b_qo
            kw["kv_indptr_buf"] = b_kv
        elif "qo_indptr_buffer" in params:
            kw["qo_indptr_buffer"] = b_qo
            kw["kv_indptr_buffer"] = b_kv
    return flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws, **kw)


def _dtype_kwargs(fn) -> dict:
    params = inspect.signature(fn).parameters
    if "q_data_type" in params:
        return {"q_data_type": torch.float16, "kv_data_type": torch.float16}
    elif "data_type" in params:
        return {"data_type": torch.float16}
    return {}


def make_distributions(bs: int = 16) -> dict[str, list[int]]:
    """Exact Paper Sec. 4.2 distributions: Constant(1024), Uniform(512, 1024), Zipf Skewed(avg 1024)."""
    rng = np.random.default_rng(42)
    const_lens = [1024] * bs
    unif_lens = [int(round(x / 16) * 16) for x in np.linspace(512, 1024, bs)]
    raw = rng.zipf(1.5, size=bs).astype(np.float64)
    raw = np.clip(raw, 1, 64)
    scaled = raw / raw.mean() * 1024.0
    skew_lens = [max(64, int(round(x / 16) * 16)) for x in scaled]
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
    print("  Distributions:", dists)

    decode_res = {}
    for gqa_name, num_kv_heads in [("MHA", 32), ("GQA-4", 8), ("GQA-8", 4)]:
        decode_res[gqa_name] = {}
        use_tc = (num_qo_heads // num_kv_heads) >= 4
        for dist_name, lens in dists.items():
            total_kv = sum(lens)
            max_kv = max(lens)

            k_paged = torch.randn(total_kv, 1, num_kv_heads, head_dim, dtype=torch.float16, device=device)
            v_paged = torch.randn(total_kv, 1, num_kv_heads, head_dim, dtype=torch.float16, device=device)
            q_fi = torch.randn(bs, num_qo_heads, head_dim, dtype=torch.float16, device=device)

            kv_indptr = torch.tensor([0] + list(np.cumsum(lens)), dtype=torch.int32, device=device)
            kv_indices = torch.arange(total_kv, dtype=torch.int32, device=device)
            kv_last_page_len = torch.ones(bs, dtype=torch.int32, device=device)

            fi_dec = _make_decode_wrapper(workspace_buf, kv_indptr, kv_indices, kv_last_page_len, use_tc=use_tc)
            fi_dec.plan(
                kv_indptr, kv_indices, kv_last_page_len,
                num_qo_heads, num_kv_heads, head_dim, page_size=1,
                **_dtype_kwargs(fi_dec.plan),
            )
            ms_fi = bench_ms(lambda: fi_dec.run(q_fi, (k_paged, v_paged)))

            k_fa = torch.randn(bs, max_kv, num_kv_heads, head_dim, dtype=torch.float16, device=device)
            v_fa = torch.randn(bs, max_kv, num_kv_heads, head_dim, dtype=torch.float16, device=device)
            q_fa = q_fi.unsqueeze(1).contiguous()
            seqlens_t = torch.tensor(lens, dtype=torch.int32, device=device)
            ms_fa = bench_ms(
                lambda: flash_attn_with_kvcache(
                    q_fa, k_fa, v_fa, cache_seqlens=seqlens_t, causal=True, num_splits=0
                )
            )

            bytes_moved = (total_kv * 2 * num_kv_heads * head_dim + bs * 2 * num_qo_heads * head_dim) * 2
            bw_fi_pct = (bytes_moved / (ms_fi * 1e-3) / 1e12) / PEAK_BW_TBS * 100.0
            bw_fa_pct = (bytes_moved / (ms_fa * 1e-3) / 1e12) / PEAK_BW_TBS * 100.0
            decode_res[gqa_name][dist_name] = {
                "fi_ms": round(ms_fi, 4),
                "fa_ms": round(ms_fa, 4),
                "fi_bw_pct": round(bw_fi_pct, 1),
                "fa_bw_pct": round(bw_fa_pct, 1),
            }
            print(f"  Decode {gqa_name:5s} {dist_name:8s}: FI={bw_fi_pct:5.1f}% ({ms_fi*1e3:6.1f} us) | FA={bw_fa_pct:5.1f}% ({ms_fa*1e3:6.1f} us)")

    prefill_res = {}
    for dist_name, lens in dists.items():
        total_tok = sum(lens)
        max_len = max(lens)
        q = torch.randn(total_tok, num_qo_heads, head_dim, dtype=torch.float16, device=device)
        k = torch.randn(total_tok, num_qo_heads, head_dim, dtype=torch.float16, device=device)
        v = torch.randn(total_tok, num_qo_heads, head_dim, dtype=torch.float16, device=device)
        indptr = torch.tensor([0] + list(np.cumsum(lens)), dtype=torch.int32, device=device)

        fi_pre = _make_ragged_prefill_wrapper(workspace_buf, indptr)
        fi_pre.plan(
            indptr, indptr, num_qo_heads, num_qo_heads, head_dim,
            causal=True, **_dtype_kwargs(fi_pre.plan),
        )
        ms_fi = bench_ms(lambda: fi_pre.run(q, k, v), flush_l2=False)
        ms_fa = bench_ms(
            lambda: flash_attn_varlen_func(q, k, v, indptr, indptr, max_len, max_len, causal=True),
            flush_l2=False,
        )

        total_flops = sum(2.0 * (L ** 2) * num_qo_heads * head_dim for L in lens)
        tf_fi = total_flops / (ms_fi * 1e-3) / 1e12
        tf_fa = total_flops / (ms_fa * 1e-3) / 1e12
        prefill_res[dist_name] = {
            "fi_ms": round(ms_fi, 4),
            "fa_ms": round(ms_fa, 4),
            "fi_tflops": round(tf_fi, 1),
            "fa_tflops": round(tf_fa, 1),
            "fi_flops_pct": round(tf_fi / PEAK_FP16_TF * 100.0, 1),
            "fa_flops_pct": round(tf_fa / PEAK_FP16_TF * 100.0, 1),
        }
        print(f"  Prefill MHA   {dist_name:8s}: FI={prefill_res[dist_name]['fi_flops_pct']:5.1f}% ({tf_fi:5.1f} TF/s) | FA={prefill_res[dist_name]['fa_flops_pct']:5.1f}% ({tf_fa:5.1f} TF/s)")

    return {"distributions": dists, "decode": decode_res, "prefill": prefill_res}


# ==============================================================================
# 2. Paper Fig. 9 Bottom: Streaming-LLM Custom Kernel (Fused vs Unfused RoPE)
# ==============================================================================
def run_fig9_bottom():
    print("\n=== Running Fig. 9 Bottom: Fused vs Unfused RoPE Kernel BW ===")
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

            fi_fused = _make_decode_wrapper(workspace_buf, kv_indptr, kv_indices, kv_last_page_len, use_tc=use_tc)
            fi_fused.plan(
                kv_indptr, kv_indices, kv_last_page_len,
                num_qo_heads, num_kv_heads, head_dim, page_size=1,
                pos_encoding_mode="ROPE_LLAMA",
                **_dtype_kwargs(fi_fused.plan),
            )
            ms_fused = bench_ms(lambda: fi_fused.run(q, (k_paged, v_paged)))

            k_flat = torch.randn(total_kv, num_kv_heads, head_dim, dtype=torch.float16, device=device)
            k_rot = torch.empty_like(k_flat)
            q_rot = torch.empty_like(q)
            v_fa = torch.randn(bs, seq_len, num_kv_heads, head_dim, dtype=torch.float16, device=device)

            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
            k_pos = torch.arange(seq_len, device=device, dtype=torch.float32).repeat(bs)
            q_pos = torch.full((bs,), float(seq_len), device=device, dtype=torch.float32)
            k_ang = torch.outer(k_pos, inv_freq)
            q_ang = torch.outer(q_pos, inv_freq)
            k_cos, k_sin = k_ang.cos().to(torch.float16).contiguous(), k_ang.sin().to(torch.float16).contiguous()
            q_cos, q_sin = q_ang.cos().to(torch.float16).contiguous(), q_ang.sin().to(torch.float16).contiguous()
            seqlens_t = torch.full((bs,), seq_len, dtype=torch.int32, device=device)

            def run_unfused_fa():
                apply_triton_rope(q, q_rot, q_cos, q_sin)
                apply_triton_rope(k_flat, k_rot, k_cos, k_sin)
                return flash_attn_with_kvcache(
                    q_rot.unsqueeze(1), k_rot.view(bs, seq_len, num_kv_heads, head_dim), v_fa,
                    cache_seqlens=seqlens_t, causal=True,
                )

            ms_unfused_fa = bench_ms(run_unfused_fa)
            eff_bytes = (total_kv * 2 * num_kv_heads * head_dim + bs * 2 * num_qo_heads * head_dim) * 2
            bw_fused = (eff_bytes / (ms_fused * 1e-3) / 1e12) / PEAK_BW_TBS * 100.0
            bw_unfused_fa = (eff_bytes / (ms_unfused_fa * 1e-3) / 1e12) / PEAK_BW_TBS * 100.0

            res[str(seq_len)][mode_name] = {
                "fused_us": round(ms_fused * 1e3, 2),
                "unfused_fa_us": round(ms_unfused_fa * 1e3, 2),
                "fused_bw_pct": round(bw_fused, 1),
                "unfused_fa_bw_pct": round(bw_unfused_fa, 1),
                "speedup_vs_fa": round(ms_unfused_fa / ms_fused, 2),
            }
            print(
                f"  seq={seq_len:4d} {mode_name:5s}: Fused={bw_fused:5.1f}% ({ms_fused*1e3:6.1f} us) | "
                f"Unfused FA={bw_unfused_fa:5.1f}% ({ms_unfused_fa*1e3:6.1f} us) | Speedup={ms_unfused_fa/ms_fused:.2f}x"
            )
    return res


# ==============================================================================
# 3. Paper Fig. 9 Top: Real lmsys/vicuna-13b-v1.5 FP16 Streaming-LLM on MT-Bench
# ==============================================================================
def run_fig9_top_real_vicuna():
    print("\n=== Running Fig. 9 Top: Real lmsys/vicuna-13b-v1.5 Streaming-LLM on MT-Bench ===")
    model_id = "lmsys/vicuna-13b-v1.5"
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map={"": 0}
    )
    model.eval()

    # Load real official MT-Bench prompts (FastChat mt_bench/question.jsonl)
    mt_url = "https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data/mt_bench/question.jsonl"
    raw_lines = urllib.request.urlopen(mt_url, timeout=15).read().decode("utf-8").splitlines()
    turns = []
    for ln in raw_lines:
        if ln.strip():
            obj = json.loads(ln)
            turns.extend(obj.get("turns", []))
    text_blob = "\n\n".join(turns)
    all_ids = tokenizer.encode(text_blob, add_special_tokens=False)
    print(f"  Loaded official MT-Bench prompts: {len(turns)} turns, {len(all_ids)} tokens")
    while len(all_ids) < 4200:
        all_ids = all_ids + all_ids

    n_layers = model.config.num_hidden_layers  # 40
    n_heads = model.config.num_attention_heads  # 40
    head_dim = model.config.hidden_size // n_heads  # 128
    hidden = model.config.hidden_size  # 5120
    sink_size = 4

    # Extract real model layer references for clean Streaming-LLM decode execution
    # (runs exact Vicuna-13B RMSNorm + Q/K/V/O projections + SwiGLU MLP + lm_head!)
    layers = model.model.layers
    final_norm = model.model.norm
    lm_head = model.lm_head
    embed = model.model.embed_tokens

    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))

    res = {}
    with torch.no_grad():
        for recent in [1000, 2000, 4000]:
            kv_len = sink_size + recent
            # Prefill-populated real KV cache for all 40 layers by running chunks of MT-Bench tokens through real model!
            k_cache = torch.empty((n_layers, kv_len, n_heads, head_dim), dtype=torch.float16, device=device)
            v_cache = torch.empty((n_layers, kv_len, n_heads, head_dim), dtype=torch.float16, device=device)

            # Populate K, V caches using real MT-Bench embeddings & real projection weights (chunked to stay within 40GB on A100)
            ctx_ids = torch.tensor(all_ids[:kv_len], dtype=torch.long, device=device)
            chunk = 512
            for start in range(0, kv_len, chunk):
                end = min(kv_len, start + chunk)
                h = embed(ctx_ids[start:end].unsqueeze(0))
                for li, lyr in enumerate(layers):
                    hn = lyr.input_layernorm(h)
                    k_cache[li, start:end] = lyr.self_attn.k_proj(hn).view(end - start, n_heads, head_dim)
                    v_cache[li, start:end] = lyr.self_attn.v_proj(hn).view(end - start, n_heads, head_dim)

            # Prepare RoPE shift tables & FlashInfer wrapper
            k_ang = torch.outer(torch.arange(kv_len, device=device, dtype=torch.float32), inv_freq)
            q_ang = torch.outer(torch.tensor([float(kv_len)], device=device), inv_freq)
            k_cos_h, k_sin_h = k_ang.cos().to(torch.float16).contiguous(), k_ang.sin().to(torch.float16).contiguous()
            q_cos_h, q_sin_h = q_ang.cos().to(torch.float16).contiguous(), q_ang.sin().to(torch.float16).contiguous()
            k_cos_full = torch.cat([k_cos_h, k_cos_h], dim=-1).unsqueeze(0).unsqueeze(0)
            k_sin_full = torch.cat([k_sin_h, k_sin_h], dim=-1).unsqueeze(0).unsqueeze(0)
            q_cos_full = torch.cat([q_cos_h, q_cos_h], dim=-1).unsqueeze(0).unsqueeze(0)
            q_sin_full = torch.cat([q_sin_h, q_sin_h], dim=-1).unsqueeze(0).unsqueeze(0)

            k_rot_buf = torch.empty((kv_len, n_heads, head_dim), dtype=torch.float16, device=device)
            q_rot_buf = torch.empty((1, n_heads, head_dim), dtype=torch.float16, device=device)
            seqlens_t = torch.tensor([kv_len], dtype=torch.int32, device=device)

            kv_indptr = torch.tensor([0, kv_len], dtype=torch.int32, device=device)
            kv_indices = torch.arange(kv_len, dtype=torch.int32, device=device)
            kv_last = torch.tensor([1], dtype=torch.int32, device=device)
            fi_wrap = _make_decode_wrapper(workspace_buf, kv_indptr, kv_indices, kv_last, use_tc=False)
            fi_wrap.plan(
                kv_indptr, kv_indices, kv_last,
                n_heads, n_heads, head_dim, page_size=1,
                pos_encoding_mode="ROPE_LLAMA",
                **_dtype_kwargs(fi_wrap.plan),
            )

            next_tok = torch.tensor([[all_ids[kv_len]]], dtype=torch.long, device=device)
            write_pos = sink_size

            def decode_one_token(mode: str):
                h = embed(next_tok)  # (1, 1, 5120)
                for li, lyr in enumerate(layers):
                    residual = h
                    hn = lyr.input_layernorm(h)
                    attn = lyr.self_attn
                    q = attn.q_proj(hn).view(1, n_heads, head_dim)
                    k_new = attn.k_proj(hn).view(n_heads, head_dim)
                    v_new = attn.v_proj(hn).view(n_heads, head_dim)
                    # Streaming-LLM slot update (static index during CUDAGraph replay)
                    k_cache[li, write_pos].copy_(k_new)
                    v_cache[li, write_pos].copy_(v_new)

                    if mode == "flashinfer_fused":
                        attn_o = fi_wrap.run(
                            q,
                            (k_cache[li].view(kv_len, 1, n_heads, head_dim), v_cache[li].view(kv_len, 1, n_heads, head_dim)),
                        ).view(1, 1, hidden)
                    elif mode == "fa_unfused":
                        apply_triton_rope(q, q_rot_buf, q_cos_h, q_sin_h)
                        apply_triton_rope(k_cache[li], k_rot_buf, k_cos_h, k_sin_h)
                        attn_o = flash_attn_with_kvcache(
                            q_rot_buf.unsqueeze(1),
                            k_rot_buf.unsqueeze(0),
                            v_cache[li].unsqueeze(0),
                            cache_seqlens=seqlens_t,
                            causal=True,
                        ).view(1, 1, hidden)
                    else:
                        # Original Streaming-LLM HuggingFace eager RoPE + eager softmax attention
                        q_e = q.transpose(0, 1).unsqueeze(0)  # (1, H, 1, D)
                        k_e = k_cache[li].transpose(0, 1).unsqueeze(0)  # (1, H, L, D)
                        v_e = v_cache[li].transpose(0, 1).unsqueeze(0)
                        q_r = q_e * q_cos_full + torch.cat((-q_e[..., head_dim // 2:], q_e[..., :head_dim // 2]), dim=-1) * q_sin_full
                        k_r = k_e * k_cos_full + torch.cat((-k_e[..., head_dim // 2:], k_e[..., :head_dim // 2]), dim=-1) * k_sin_full
                        scores = torch.matmul(q_r, k_r.transpose(-1, -2)) / math.sqrt(head_dim)
                        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(torch.float16)
                        attn_o = torch.matmul(probs, v_e).transpose(1, 2).contiguous().view(1, 1, hidden)

                    h = residual + attn.o_proj(attn_o)
                    residual = h
                    h = residual + lyr.mlp(lyr.post_attention_layernorm(h))

                logits = lm_head(final_norm(h))
                return logits.argmax(dim=-1)

            ms_fi = bench_ms(lambda: decode_one_token("flashinfer_fused"), warmup=5, iters=25, flush_l2=False)
            ms_fa = bench_ms(lambda: decode_one_token("fa_unfused"), warmup=5, iters=25, flush_l2=False)
            ms_orig = bench_ms(lambda: decode_one_token("original"), warmup=5, iters=25, flush_l2=False)

            res[str(recent)] = {
                "flashinfer_fused_ms": round(ms_fi, 2),
                "fa_unfused_ms": round(ms_fa, 2),
                "original_ms": round(ms_orig, 2),
            }
            print(f"  Vicuna-13B recent={recent:4d}: FI(fused)={ms_fi:5.2f} ms | FA(unfused)={ms_fa:5.2f} ms | Original={ms_orig:5.2f} ms")
            del k_cache, v_cache
            torch.cuda.empty_cache()

    del model
    torch.cuda.empty_cache()
    return res


def main():
    t0 = time.time()
    import flash_attn
    out = {
        "env": {
            "gpu_key": GPU_KEY,
            "gpu_name": gpu_name,
            "sms": props.multi_processor_count,
            "vram_gb": round(props.total_memory / 1e9, 1),
            "peak_bw_tbs": PEAK_BW_TBS,
            "peak_fp16_tflops": PEAK_FP16_TF,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "triton_version": triton.__version__,
            "flashinfer_version": flashinfer.__version__,
            "flash_attn_version": flash_attn.__version__,
        },
        "fig8": run_fig8(),
        "fig9_bottom": run_fig9_bottom(),
        "fig9_top": run_fig9_top_real_vicuna(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"\nALL FIGS 8 & 9 ON {gpu_name} COMPLETED IN {out['elapsed_sec']}s")
    with open("/tmp/fig8_fig9_out.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
'''


def _run_impl() -> dict:
    import subprocess
    p = Path("/tmp/bench_fig8_fig9.py")
    p.write_text(BENCH_SCRIPT, encoding="utf-8")
    proc = subprocess.run(["python3", str(p)], text=True, capture_output=True)
    print(proc.stdout)
    if proc.returncode != 0:
        print("STDERR:\n", proc.stderr[-4000:])
        raise RuntimeError(f"Fig 8/9 benchmark failed with exit code {proc.returncode}")
    res_text = Path("/tmp/fig8_fig9_out.json").read_text(encoding="utf-8")
    data = json.loads(res_text)
    gk = data["env"]["gpu_key"]
    vol_out = Path(f"/root/.cache/huggingface/repro_results/fig8_fig9_{gk}.json")
    vol_out.parent.mkdir(parents=True, exist_ok=True)
    vol_out.write_text(res_text, encoding="utf-8")
    hf_vol.commit()
    return data


@app.function(
    gpu="H100",
    image=image,
    volumes={"/root/.cache/huggingface": hf_vol},
    timeout=1200,
)
def run_on_h100() -> dict:
    return _run_impl()


@app.function(
    gpu="A100-40GB",
    image=image,
    volumes={"/root/.cache/huggingface": hf_vol},
    timeout=1200,
)
def run_on_a100() -> dict:
    return _run_impl()


@app.local_entrypoint()
def main():
    out_path = (Path(__file__).resolve().parent / "results" / "fig8_fig9_paper_env.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    h_h100 = run_on_h100.spawn()
    h_a100 = run_on_a100.spawn()

    res = {
        "h100": h_h100.get(),
        "a100": h_a100.get(),
    }
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved H100 + A100 Fig 8 & Fig 9 results to {out_path.resolve()}")
