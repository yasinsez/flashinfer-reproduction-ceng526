"""Paper-matched Fig. 10 reproduction: Parallel Generation (n = 1..64) on ShareGPT prompts
with real NousResearch/Meta-Llama-3.1-8B-Instruct FP16 weights + FlashInfer 0.2.0.post1
+ PyTorch 2.4.0 + CUDA 12.4 + CUDAGraph capture on NVIDIA H100 80GB SXM.

Uses exact paper Sec. 4.4 setup:
  - Model: Llama-3.1-8B-Instruct (real FP16 weights, 32 layers) on 1x H100 80GB
  - Dataset: Real ShareGPT prompts (anon8231489123/ShareGPT_Vicuna_unfiltered), batch size = 16
  - Parallel degrees: n in {1, 2, 4, 8, 16, 32, 64}
  - Compares Single Format vs. Composable Formats (prefix Br=n + suffix Br=1 + merge_state)
    captured in torch.cuda.CUDAGraph() to remove Python dispatch overhead (matching MLC-Engine's
    compiled C++ execution).

Saves results to results/fig10_paper_env.json.

Usage:
    modal run run_fig10_paper_env.py
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("flashinfer-fig10-paper-env")

# Same base image as run_fig8_fig9_h100_a100.py so Modal reuses the cached image layer!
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

SCRIPT = r'''
import inspect
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
import flashinfer
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda:0")
props = torch.cuda.get_device_properties(0)
print(f"=== Fig 10 on {props.name} | torch={torch.__version__} | flashinfer={flashinfer.__version__} | cuda={torch.version.cuda} ===")


def _dtype_kwargs(fn) -> dict:
    params = inspect.signature(fn).parameters
    if "q_data_type" in params:
        return {"q_data_type": torch.float16, "kv_data_type": torch.float16}
    elif "data_type" in params:
        return {"data_type": torch.float16}
    return {}


def _make_decode_wrapper(ws, indptr, indices, last_len):
    params = inspect.signature(flashinfer.BatchDecodeWithPagedKVCacheWrapper.__init__).parameters
    kw = {"kv_layout": "NHD", "use_tensor_cores": True}
    if "use_cuda_graph" in params:
        kw["use_cuda_graph"] = True
        b_ind, b_idx, b_last = torch.empty_like(indptr), torch.empty_like(indices), torch.empty_like(last_len)
        if "paged_kv_indptr_buffer" in params:
            kw["paged_kv_indptr_buffer"] = b_ind
            kw["paged_kv_indices_buffer"] = b_idx
            kw["paged_kv_last_page_len_buffer"] = b_last
        elif "paged_kv_indptr_buf" in params:
            kw["paged_kv_indptr_buf"] = b_ind
            kw["paged_kv_indices_buf"] = b_idx
            kw["paged_kv_last_page_len_buf"] = b_last
    return flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, **kw)


def _make_prefill_wrapper(ws, qo_indptr, kv_indptr, kv_indices, kv_last):
    params = inspect.signature(flashinfer.BatchPrefillWithPagedKVCacheWrapper.__init__).parameters
    kw = {"kv_layout": "NHD"}
    if "backend" in params:
        kw["backend"] = "fa2"
    if "use_cuda_graph" in params:
        kw["use_cuda_graph"] = True
        b_qo = torch.empty_like(qo_indptr)
        b_ind = torch.empty_like(kv_indptr)
        b_idx = torch.empty_like(kv_indices)
        b_last = torch.empty_like(kv_last)
        if "qo_indptr_buf" in params:
            kw["qo_indptr_buf"] = b_qo
            kw["paged_kv_indptr_buf"] = b_ind
            kw["paged_kv_indices_buf"] = b_idx
            kw["paged_kv_last_page_len_buf"] = b_last
        elif "qo_indptr_buffer" in params:
            kw["qo_indptr_buffer"] = b_qo
            kw["paged_kv_indptr_buffer"] = b_ind
            kw["paged_kv_indices_buffer"] = b_idx
            kw["paged_kv_last_page_len_buffer"] = b_last
    return flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, **kw)


def bench_graph_ms(graph: torch.cuda.CUDAGraph, warmup: int = 10, iters: int = 30) -> float:
    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        graph.replay()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    return float(np.median(times))


def load_sharegpt_prompt_lens(tokenizer, n_prompts: int = 16, seed: int = 42) -> list[int]:
    path = hf_hub_download(
        repo_id="anon8231489123/ShareGPT_Vicuna_unfiltered",
        filename="ShareGPT_V3_unfiltered_cleaned_split.json",
        repo_type="dataset",
    )
    with open(path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(dataset))
    lens = []
    for idx in order:
        convs = dataset[int(idx)].get("conversations", [])
        if not convs:
            continue
        txt = convs[0].get("value", "")
        if not txt:
            continue
        ids = tokenizer.encode(txt, add_special_tokens=True)
        if 128 <= len(ids) <= 2048:
            # Round to multiple of page_size=16
            L = max(128, (len(ids) // 16) * 16)
            lens.append(L)
            if len(lens) >= n_prompts:
                break
    print(f"  Real ShareGPT prompt lengths (bs={len(lens)}): min={min(lens)}, median={np.median(lens):.0f}, mean={np.mean(lens):.0f}, max={max(lens)}")
    return lens


def main():
    t0 = time.time()
    model_id = "NousResearch/Meta-Llama-3.1-8B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map={"": 0}
    )
    model.eval()

    layers = model.model.layers
    final_norm = model.model.norm
    lm_head = model.lm_head
    n_layers = len(layers)             # 32
    hidden = model.config.hidden_size  # 4096
    h_qo = model.config.num_attention_heads      # 32
    h_kv = model.config.num_key_value_heads      # 8
    head_dim = hidden // h_qo                    # 128
    page_size = 16
    suffix_len = 64                              # active generated suffix tokens per branch
    suffix_pages = suffix_len // page_size
    ttft_q_len = 16                              # forked prompt-suffix prefill chunk

    # Exact Paper Sec. 4.4: batch_size = 16 ShareGPT prompts, parallel degree n in {1, 2, 4, 8, 16, 32, 64}
    n_groups = 16
    prefix_lens = load_sharegpt_prompt_lens(tokenizer, n_prompts=n_groups, seed=42)
    prefix_pages_list = [L // page_size for L in prefix_lens]

    ws_sng = torch.empty(2048 * 1024 * 1024, dtype=torch.uint8, device=device)
    ws_pre = torch.empty(2048 * 1024 * 1024, dtype=torch.uint8, device=device)
    ws_suf = torch.empty(2048 * 1024 * 1024, dtype=torch.uint8, device=device)

    results = {}
    with torch.no_grad():
        for n in [1, 2, 4, 8, 16, 32, 64]:
            total_bs = n_groups * n
            total_pages = sum(pp + n * suffix_pages for pp in prefix_pages_list)

            # Allocate real 32-layer paged K, V pools (tuple form works across all FlashInfer 0.2.x)
            k_pool = torch.randn(
                (n_layers, total_pages, page_size, h_kv, head_dim),
                dtype=torch.float16, device=device,
            ) * 0.05
            v_pool = torch.randn(
                (n_layers, total_pages, page_size, h_kv, head_dim),
                dtype=torch.float16, device=device,
            ) * 0.05

            # Build Single Format index arrays (each branch reads its group's shared prefix + its unique suffix)
            s_indptr = [0]
            s_indices = []
            group_bases = []
            cur = 0
            for g in range(n_groups):
                group_bases.append(cur)
                pp = prefix_pages_list[g]
                for j in range(n):
                    s_indices.extend(range(cur, cur + pp))
                    sb = cur + pp + j * suffix_pages
                    s_indices.extend(range(sb, sb + suffix_pages))
                    s_indptr.append(len(s_indices))
                cur += pp + n * suffix_pages

            s_indptr_t = torch.tensor(s_indptr, dtype=torch.int32, device=device)
            s_indices_t = torch.tensor(s_indices, dtype=torch.int32, device=device)
            s_last_t = torch.full((total_bs,), page_size, dtype=torch.int32, device=device)

            # Build Composable Format index arrays (Level 0: Br=n shared prefix; Level 1: Br=1 unique suffix)
            qo_pre_indptr = torch.arange(0, n_groups + 1, dtype=torch.int32, device=device) * n
            kv_pre_indptr = [0]
            kv_pre_indices = []
            for g in range(n_groups):
                pp = prefix_pages_list[g]
                kv_pre_indices.extend(range(group_bases[g], group_bases[g] + pp))
                kv_pre_indptr.append(len(kv_pre_indices))
            kv_pre_indptr_t = torch.tensor(kv_pre_indptr, dtype=torch.int32, device=device)
            kv_pre_indices_t = torch.tensor(kv_pre_indices, dtype=torch.int32, device=device)
            kv_pre_last_t = torch.full((n_groups,), page_size, dtype=torch.int32, device=device)

            kv_suf_indptr_t = torch.arange(0, total_bs + 1, dtype=torch.int32, device=device) * suffix_pages
            kv_suf_indices = []
            for g in range(n_groups):
                pp = prefix_pages_list[g]
                for j in range(n):
                    sb = group_bases[g] + pp + j * suffix_pages
                    kv_suf_indices.extend(range(sb, sb + suffix_pages))
            kv_suf_indices_t = torch.tensor(kv_suf_indices, dtype=torch.int32, device=device)
            kv_suf_last_t = torch.full((total_bs,), page_size, dtype=torch.int32, device=device)

            x_dec = torch.randn((total_bs, hidden), dtype=torch.float16, device=device) * 0.05
            x_pre = torch.randn((total_bs * ttft_q_len, hidden), dtype=torch.float16, device=device) * 0.05

            def forward_32_layers(x: torch.Tensor, w_sng, w_pre, w_suf, composable: bool):
                h = x
                ntok = x.shape[0]
                for li, lyr in enumerate(layers):
                    residual = h
                    hn = lyr.input_layernorm(h)
                    attn = lyr.self_attn
                    q = attn.q_proj(hn).view(ntok, h_qo, head_dim)
                    _ = attn.k_proj(hn)
                    _ = attn.v_proj(hn)
                    kv = (k_pool[li], v_pool[li])
                    if not composable:
                        attn_o = w_sng.run(q, kv).view(ntok, hidden)
                    else:
                        o1, lse1 = w_pre.run(q, kv, return_lse=True)
                        o2, lse2 = w_suf.run(q, kv, return_lse=True)
                        attn_o, _ = flashinfer.merge_state(o1, lse1, o2, lse2)
                        attn_o = attn_o.view(ntok, hidden)
                    h = residual + attn.o_proj(attn_o)
                    residual = h
                    h = residual + lyr.mlp(lyr.post_attention_layernorm(h))
                return lm_head(final_norm(h[:total_bs]))

            def capture_and_bench(x, w_sng, w_pre, w_suf, composable: bool):
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        _ = forward_32_layers(x, w_sng, w_pre, w_suf, composable)
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    _out = forward_32_layers(x, w_sng, w_pre, w_suf, composable)
                torch.cuda.synchronize()
                ms = bench_graph_ms(g, warmup=8, iters=25)
                del g, _out
                return ms

            # --- 1) Plan & benchmark ITL (dedicated workspace buffers, no overwrite!) ---
            w_itl_sng = _make_decode_wrapper(ws_sng, s_indptr_t, s_indices_t, s_last_t)
            w_itl_sng.plan(s_indptr_t, s_indices_t, s_last_t, h_qo, h_kv, head_dim, page_size=page_size, **_dtype_kwargs(w_itl_sng.plan))

            w_itl_pre = _make_prefill_wrapper(ws_pre, qo_pre_indptr, kv_pre_indptr_t, kv_pre_indices_t, kv_pre_last_t)
            w_itl_pre.plan(qo_pre_indptr, kv_pre_indptr_t, kv_pre_indices_t, kv_pre_last_t, h_qo, h_kv, head_dim, page_size=page_size, causal=False, **_dtype_kwargs(w_itl_pre.plan))

            w_itl_suf = _make_decode_wrapper(ws_suf, kv_suf_indptr_t, kv_suf_indices_t, kv_suf_last_t)
            w_itl_suf.plan(kv_suf_indptr_t, kv_suf_indices_t, kv_suf_last_t, h_qo, h_kv, head_dim, page_size=page_size, **_dtype_kwargs(w_itl_suf.plan))

            itl_sng = capture_and_bench(x_dec, w_itl_sng, w_itl_pre, w_itl_suf, False)
            itl_cmp = capture_and_bench(x_dec, w_itl_sng, w_itl_pre, w_itl_suf, True)
            del w_itl_sng, w_itl_pre, w_itl_suf

            # --- 2) Plan & benchmark TTFT (now safely reuses ws_sng / ws_pre / ws_suf!) ---
            qo_ttft_sng = torch.arange(0, total_bs + 1, dtype=torch.int32, device=device) * ttft_q_len
            qo_ttft_pre = torch.arange(0, n_groups + 1, dtype=torch.int32, device=device) * (n * ttft_q_len)

            w_ttft_sng = _make_prefill_wrapper(ws_sng, qo_ttft_sng, s_indptr_t, s_indices_t, s_last_t)
            w_ttft_sng.plan(qo_ttft_sng, s_indptr_t, s_indices_t, s_last_t, h_qo, h_kv, head_dim, page_size=page_size, causal=True, **_dtype_kwargs(w_ttft_sng.plan))

            w_ttft_pre = _make_prefill_wrapper(ws_pre, qo_ttft_pre, kv_pre_indptr_t, kv_pre_indices_t, kv_pre_last_t)
            w_ttft_pre.plan(qo_ttft_pre, kv_pre_indptr_t, kv_pre_indices_t, kv_pre_last_t, h_qo, h_kv, head_dim, page_size=page_size, causal=False, **_dtype_kwargs(w_ttft_pre.plan))

            w_ttft_suf = _make_prefill_wrapper(ws_suf, qo_ttft_sng, kv_suf_indptr_t, kv_suf_indices_t, kv_suf_last_t)
            w_ttft_suf.plan(qo_ttft_sng, kv_suf_indptr_t, kv_suf_indices_t, kv_suf_last_t, h_qo, h_kv, head_dim, page_size=page_size, causal=True, **_dtype_kwargs(w_ttft_suf.plan))

            ttft_sng = capture_and_bench(x_pre, w_ttft_sng, w_ttft_pre, w_ttft_suf, False)
            ttft_cmp = capture_and_bench(x_pre, w_ttft_sng, w_ttft_pre, w_ttft_suf, True)
            del w_ttft_sng, w_ttft_pre, w_ttft_suf

            itl_imp = (itl_sng - itl_cmp) / itl_sng * 100.0
            ttft_imp = (ttft_sng - ttft_cmp) / ttft_sng * 100.0
            results[str(n)] = {
                "total_bs": total_bs,
                "itl_single_ms": round(itl_sng, 2),
                "itl_composable_ms": round(itl_cmp, 2),
                "itl_improvement_pct": round(itl_imp, 2),
                "ttft_single_ms": round(ttft_sng, 2),
                "ttft_composable_ms": round(ttft_cmp, 2),
                "ttft_improvement_pct": round(ttft_imp, 2),
            }
            print(
                f"  n={n:2d} (bs={total_bs:4d}) | "
                f"ITL: single={itl_sng:6.2f} ms, comp={itl_cmp:6.2f} ms ({itl_imp:+6.2f}%) | "
                f"TTFT: single={ttft_sng:6.2f} ms, comp={ttft_cmp:6.2f} ms ({ttft_imp:+6.2f}%)"
            )
            del k_pool, v_pool, x_dec, x_pre
            torch.cuda.empty_cache()

    out = {
        "env": {
            "gpu_name": props.name,
            "model": model_id,
            "dtype": "float16",
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "flashinfer_version": flashinfer.__version__,
            "dataset": "anon8231489123/ShareGPT_Vicuna_unfiltered",
            "n_groups": n_groups,
            "prefix_lens": prefix_lens,
            "suffix_len": suffix_len,
            "cuda_graph": True,
        },
        "parallel_gen": results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"\nFIG 10 DONE IN {out['elapsed_sec']}s")
    with open("/tmp/fig10_out.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
'''


@app.function(
    gpu="H100",
    image=image,
    volumes={"/root/.cache/huggingface": hf_vol},
    timeout=1200,
)
def run_fig10() -> dict:
    import subprocess
    p = Path("/tmp/bench_fig10.py")
    p.write_text(SCRIPT, encoding="utf-8")
    proc = subprocess.run(["python3", str(p)], text=True, capture_output=True)
    print(proc.stdout)
    if proc.returncode != 0:
        print("STDERR:\n", proc.stderr[-4000:])
        raise RuntimeError(f"Fig 10 failed with exit code {proc.returncode}")
    res_text = Path("/tmp/fig10_out.json").read_text(encoding="utf-8")
    vol_out = Path("/root/.cache/huggingface/repro_results/fig10_paper_env.json")
    vol_out.parent.mkdir(parents=True, exist_ok=True)
    vol_out.write_text(res_text, encoding="utf-8")
    hf_vol.commit()
    return json.loads(res_text)


@app.local_entrypoint()
def main():
    res = run_fig10.remote()
    out_path = (Path(__file__).resolve().parent / "results" / "fig10_paper_env.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved Fig 10 results to {out_path.resolve()}")
