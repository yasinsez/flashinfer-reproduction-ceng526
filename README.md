# FlashInfer (MLSys 2025) — Reproduction for CENG526

Reproduction of the main experiments of *FlashInfer: Efficient and Customizable Attention Engine for
LLM Inference Serving* (Ye et al., MLSys 2025, [arXiv:2501.01005](https://arxiv.org/abs/2501.01005))
on NVIDIA H100 80GB SXM and A100 40GB SXM GPUs rented through [Modal](https://modal.com).

Every number shown in the presentation comes from the JSON files in [`results/`](results/).
The plots in [`figures/`](figures/) are drawn from those files by [`plot_results.py`](plot_results.py).

## Scripts → paper figures

| Script | Paper figure | GPU(s) | Software stack | Output |
|---|---|---|---|---|
| `run_fig7_paper_env.py` | Fig. 7: end-to-end serving, SGLang + FlashInfer vs. Triton backend | 1× H100 (Llama-3.1-8B), 4× H100 TP=4 (Llama-3.1-70B) | Docker `lmsysorg/sglang:v0.3.4-cu124` (SGLang 0.3.4, Triton 3.0, PyTorch 2.4.0+cu121, **FlashInfer 0.1.6** bundled by that image) | `results/fig7_paper_env.json` |
| `run_fig8_fig9_h100_a100.py` | Fig. 8: kernel performance vs. sequence-length distribution; Fig. 9: fused-RoPE kernel BW + Vicuna-13B decode ITL | H100 and A100-40GB | CUDA 12.4.1, PyTorch 2.4.0, FlashInfer 0.2.0.post1, FlashAttention 2.6.3 | `results/fig8_fig9_paper_env.json` |
| `run_kernel_benchmarks.py` | Fig. 8 with Hopper-native kernels (FA3 vs. FA3), Fig. 9 kernels, Table 5, Fig. 12 | H100 | Docker `lmsysorg/sglang:v0.4.7.post1-cu124` (FlashInfer 0.2.6.post1, PyTorch 2.7.1+cu126, FA3 from `sgl_kernel`) | `results/kernel_results.json` |
| `run_composable_bench.py` | Table 5: shared-prefix kernels, composable vs. single format (MHA & GQA-4) | H100 | `lmsysorg/sglang:v0.4.7.post1-cu124` | `results/composable_results.json` |
| `run_fig10_paper_env.py` | Fig. 10: parallel generation n = 1…64, real Llama-3.1-8B weights + ShareGPT prompts, CUDAGraph | H100 | CUDA 12.4.1, PyTorch 2.4.0, FlashInfer 0.2.0.post1 | `results/fig10_paper_env.json` |
| `run_exact_fig9_fig10.py` | Earlier Fig. 9-top / Fig. 10 run | H100 | `lmsysorg/sglang:v0.4.7.post1-cu124` | `results/fig9_top_and_fig10.json` |
| `run_e2e_sglang.py` | Fig. 7 on a newer SGLang stack (for comparison) | H100 | `lmsysorg/sglang:v0.4.7.post1-cu124` | `results/e2e_results.json` |
| `probe_env.py`, `probe_v034.py` | Environment probes (installed versions, available backends) | H100 / CPU | — | stdout |
| `plot_results.py` | Draws `figures/repro_*.png` from `results/` | local | matplotlib | `figures/` |

## How to run

```bash
pip install modal && modal setup          # one-time login
modal run run_fig7_paper_env.py           # same pattern for every run_*.py script
python3 plot_results.py                   # redraw the figures from results/*.json
```

The scripts download model weights (Llama-3.1-8B/70B-Instruct, Vicuna-13B v1.5) and ShareGPT from
Hugging Face into a Modal volume named `hf-cache-flashinfer`.

## Main results vs. the paper

| Claim (paper) | Paper | Ours | Match? |
|---|---|---|---|
| Fig. 7: ITL reduction vs. Triton backend | 29–69% | 19–72% (8B: −62% ShareGPT, −72% Variable; 70B: −19%, −26%) | ✓ direction and range |
| Fig. 8: decode MHA bandwidth, skewed lengths (FI vs. FA) | H100 73 vs 53%, A100 70 vs 59% | H100 68 vs 40%, A100 71 vs 47% | ✓ |
| Fig. 8: prefill FLOPs, H100 skewed | 48 vs 44% | FA3 vs FA3: 50 vs 46% | ✓ |
| Fig. 9: fused-RoPE Vicuna-13B ITL, H100 / A100 | 13.2–13.4 / 24.2–24.5 ms | 12.1–12.8 / 23.5–25.2 ms | ✓ |
| Table 5: composable formats, MHA, batch 64, 32K prefix | ~16× | 13.6× | ✓ |
| Fig. 10: parallel generation ITL, n = 4 | −13.7 to −17.4% | +4.4% (slower); −9.1% at n = 64 | ✗ (see notes) |

## Known differences and their causes

- **Fig. 7 software version.** The official SGLang 0.3.4 image ships FlashInfer 0.1.6, while the paper
  reports FlashInfer 0.2. Our 70B ShareGPT gain is smaller (−19% vs. −50%) mainly because our Triton
  baseline was much faster (25.9 vs. 48.3 ms ITL). Runs are short (48–120 requests), and the request
  rate was not tuned to keep P99 TTFT < 200 ms as in the paper, so median ITL is the fair metric.
- **Fig. 8 prefill.** `run_fig8_fig9_h100_a100.py` forces FlashInfer's `backend="fa2"`, and the
  baseline (FlashAttention 2.6.3) is also FA2-class, so the same script runs on A100 and H100. Prefill
  is compute-bound, and FA2-class kernels cannot use Hopper's WGMMA/TMA, so on H100 both reach only
  15–30% of peak. The H100 prefill panel in `figures/repro_dynamism.png` therefore uses the FA3-vs-FA3
  run from `run_kernel_benchmarks.py`, which matches the paper. On A100 (no FA3), FlashInfer 0.2.0
  prefill trails FlashAttention 2.6.3 (26/24/40% vs. 46/37/56%); we have not isolated the cause.
- **Fig. 8 GQA decode.** With FlashInfer 0.2.0, GQA-4/8 decode is roughly tied with FlashAttention.
  With FlashInfer 0.2.6, FlashInfer is ahead, as in the paper.
- **Fig. 9 harness.** The Vicuna-13B ITL is a batch-1 decode step over real weights and a
  sink + recent-window KV cache (MT-Bench prompts), not the full Streaming-LLM generation system.
  FlashInfer's built-in fused-RoPE decode (`pos_encoding_mode="ROPE_LLAMA"`) is used.
- **Fig. 10.** ShareGPT shared prefixes are short (~190–1000 tokens) and fit in L2 cache, so the
  composable format's extra kernel and merge cost more than they save until n ≥ 16. The kernel benchmark
  (Table 5) shows the gain needs long prefixes, as the paper's Appendix G.2 also notes. Our harness is
  not MLC-Engine.

## AI use

This reproduction was done with an AI assistant (Claude, via Claude Code). The AI wrote the scripts
and the plotting code and ran the experiments on Modal under the author's account. The author
directed the work and reviewed the results and their differences from the paper, but has not
reviewed every script line by line.
