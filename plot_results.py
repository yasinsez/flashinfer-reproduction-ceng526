"""Draw the reproduced plots matching FlashInfer paper Figures 7, 8, 9 and 10 from results/*.json
(H100 80GB SXM 1x/4x and A100 40GB SXM; software versions per experiment are listed in README.md).

Usage:
    python3 plot_results.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import FixedFormatter, FixedLocator
import numpy as np

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
# Also refresh the copies used by the slide deck when this runs inside the course workspace
DECK_DIR = ROOT.parent / "Presentation" / "assets" / "reproduced"

# Exact Paper Figure palette (Figs. 7, 8, 9)
SKY = "#6BAED6"       # light sky blue (Triton / FA MHA / Original)
MED_BLUE = "#3182BD"  # medium blue (FA Unfused RoPE)
NAVY = "#08306B"      # dark navy (FlashInfer hatched / GQA-8)
BLACK = "#0F172A"
GRID = "#94A3B8"

mpl.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#0F172A",
    "axes.linewidth": 0.9,
    "text.color": BLACK,
    "axes.labelcolor": BLACK,
    "xtick.color": BLACK,
    "ytick.color": BLACK,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "DejaVu Sans", "Arial"],
    "hatch.linewidth": 0.85,
})


def style_bar_axis(ax):
    ax.grid(axis="y", linestyle="--", color=GRID, linewidth=0.65, alpha=0.8)
    ax.set_axisbelow(True)


# ==============================================================================
# 1. repro_e2e.png — Exact 2x2 Twin of Paper Figure 7 (1xH100 8B + 4xH100 70B)
# ==============================================================================
def plot_fig7_e2e():
    data = json.loads((RES_DIR / "fig7_paper_env.json").read_text())
    d8 = data["llama3_8b_1xh100"]
    d70 = data["llama3_70b_4xh100"]

    workloads = ["ShareGPT", "Variable"]
    x = np.arange(len(workloads))
    w = 0.34

    fig, axes = plt.subplots(2, 2, figsize=(6.2, 5.4), dpi=300)
    fig.subplots_adjust(hspace=0.62, wspace=0.28, left=0.11, right=0.98, top=0.90, bottom=0.14)
    fig.suptitle("Reproduced: SGLang v0.3.4 (CUDA 12.4, PyTorch 2.4, Triton 3.0)", fontsize=9.8, fontweight="bold", y=0.975)

    def draw_pair(ax, d, metric_key, ylabel, title_txt, ylim, yticks, pad_y):
        tr_vals = [d["triton"][k][metric_key] for k in workloads]
        fi_vals = [d["flashinfer"][k][metric_key] for k in workloads]
        b1 = ax.bar(x - w / 2, tr_vals, w, color=SKY, edgecolor=BLACK, linewidth=0.8, label="SGLang (Triton 3.0)")
        b2 = ax.bar(x + w / 2, fi_vals, w, color=NAVY, edgecolor="#FFFFFF", linewidth=0.8, hatch="///", label="SGLang (FlashInfer)")
        ax.bar(x + w / 2, fi_vals, w, color="none", edgecolor=BLACK, linewidth=0.8)
        for b, v in zip(b1, tr_vals):
            ax.text(b.get_x() + b.get_width() / 2, v + pad_y, f"{v:.1f}", ha="center", va="bottom", fontsize=8.2)
        for b, v in zip(b2, fi_vals):
            ax.text(b.get_x() + b.get_width() / 2, v + pad_y, f"{v:.1f}", ha="center", va="bottom", fontsize=8.2)
        ax.set_title(title_txt, fontsize=8.8, pad=5)
        ax.set_ylabel(ylabel, fontsize=8.2)
        ax.set_xlabel("Workload", fontsize=8.2)
        ax.set_xticks(x)
        ax.set_xticklabels(workloads, fontsize=8.4)
        ax.set_ylim(0, ylim)
        ax.set_yticks(yticks)
        ax.tick_params(labelsize=8.0)
        style_bar_axis(ax)

    # Top row: ITL
    draw_pair(axes[0, 0], d8,  "median_itl_ms",  "Inter-Token Latency (ms)", "Llama 3.1 8B Instruct (1×H100)",  48, [0, 10, 20, 30, 40], 1.1)
    draw_pair(axes[0, 1], d70, "median_itl_ms",  "Inter-Token Latency (ms)", "Llama 3.1 70B Instruct (4×H100)", 48, [0, 10, 20, 30, 40], 1.1)

    # Bottom row: TTFT
    draw_pair(axes[1, 0], d8,  "median_ttft_ms", "Time-To-First-Token (ms)", "Llama 3.1 8B Instruct (1×H100)",  195, [0, 30, 60, 90, 120, 150, 180], 4.5)
    draw_pair(axes[1, 1], d70, "median_ttft_ms", "Time-To-First-Token (ms)", "Llama 3.1 70B Instruct (4×H100)", 195, [0, 30, 60, 90, 120, 150, 180], 4.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.54, 0.515), ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.0)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.54, 0.012), ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.0)

    out = OUT_DIR / "repro_e2e.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


# ==============================================================================
# 2. repro_dynamism.png — Exact 2x2 Twin of Paper Figure 8 (H100 + A100 40GB)
# ==============================================================================
def plot_fig8_dynamism():
    data = json.loads((RES_DIR / "fig8_fig9_paper_env.json").read_text())
    # H100 prefill is compute-bound: compare Hopper-native FA3-class kernels on both sides,
    # as the paper does (FlashInfer 0.2.6 backend="fa3" vs FA3 kernel; run_kernel_benchmarks.py).
    fa3 = json.loads((RES_DIR / "kernel_results.json").read_text())["fig8_dynamism"]
    dists = ["Constant", "Uniform", "Skewed"]
    x = np.arange(len(dists))

    fig, axes = plt.subplots(2, 2, figsize=(6.3, 5.5), dpi=300)
    fig.subplots_adjust(hspace=0.72, wspace=0.25, left=0.10, right=0.98, top=0.90, bottom=0.14)
    fig.suptitle("Reproduced: FlashInfer 0.2.0 vs. FlashAttention 2.6.3 (CUDA 12.4, PyTorch 2.4)\nH100 prefill: FA3 vs. FA3 (FlashInfer 0.2.6, CUDA 12.6)", fontsize=8.4, fontweight="bold", y=0.99)

    def draw_decode(ax, f8, title_txt):
        w = 0.132
        offs = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]) * w
        specs = [
            ("FlashInfer (MHA)",       [f8["decode"]["MHA"][d]["fi_bw_pct"] for d in dists],   "#FFFFFF", BLACK,     "///", False),
            ("FlashAttention (MHA)",   [f8["decode"]["MHA"][d]["fa_bw_pct"] for d in dists],   "#FFFFFF", BLACK,     "",    False),
            ("FlashInfer (GQA-4)",     [f8["decode"]["GQA-4"][d]["fi_bw_pct"] for d in dists], SKY,       BLACK,     "///", False),
            ("FlashAttention (GQA-4)", [f8["decode"]["GQA-4"][d]["fa_bw_pct"] for d in dists], SKY,       BLACK,     "",    False),
            ("FlashInfer (GQA-8)",     [f8["decode"]["GQA-8"][d]["fi_bw_pct"] for d in dists], NAVY,      "#FFFFFF", "///", True),
            ("FlashAttention (GQA-8)", [f8["decode"]["GQA-8"][d]["fa_bw_pct"] for d in dists], NAVY,      BLACK,     "",    False),
        ]
        for (lbl_s, vals, fc, ec, h, reoutline), off in zip(specs, offs):
            bars = ax.bar(x + off, vals, w, color=fc, edgecolor=ec, linewidth=0.7, hatch=h, label=lbl_s)
            if reoutline:
                ax.bar(x + off, vals, w, color="none", edgecolor=BLACK, linewidth=0.7)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{int(round(v))}", ha="center", va="bottom", fontsize=6.4, rotation=65)
        ax.set_title(title_txt, fontsize=9.0, pad=5)
        ax.set_ylabel("Bandwidth Utilization (%)", fontsize=8.0)
        ax.set_xlabel("Sequence Length Distribution", fontsize=7.8)
        ax.set_xticks(x)
        ax.set_xticklabels(dists, fontsize=8.0)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.tick_params(labelsize=7.6)
        style_bar_axis(ax)

    def draw_prefill(ax, f8, title_txt):
        w2 = 0.28
        fi_pf = [f8["prefill"][d]["fi_flops_pct"] for d in dists]
        fa_pf = [f8["prefill"][d]["fa_flops_pct"] for d in dists]
        bp1 = ax.bar(x - w2 / 2, fi_pf, w2, color=SKY, edgecolor=BLACK, linewidth=0.75, hatch="///", label="FlashInfer(MHA)")
        bp2 = ax.bar(x + w2 / 2, fa_pf, w2, color=SKY, edgecolor=BLACK, linewidth=0.75, label="FlashAttention(MHA)")
        for b, v in zip(bp1, fi_pf):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{int(round(v))}", ha="center", va="bottom", fontsize=7.5, rotation=60)
        for b, v in zip(bp2, fa_pf):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{int(round(v))}", ha="center", va="bottom", fontsize=7.5, rotation=60)
        ax.set_title(title_txt, fontsize=9.0, pad=5)
        ax.set_ylabel("FLOPs Utilization (%)", fontsize=8.0)
        ax.set_xlabel("Sequence Length Distribution", fontsize=7.8)
        ax.set_xticks(x)
        ax.set_xticklabels(dists, fontsize=8.0)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.tick_params(labelsize=7.6)
        style_bar_axis(ax)

    draw_decode(axes[0, 0],  data["h100"]["fig8"], "H100 SXM 80GB")
    draw_decode(axes[0, 1],  data["a100"]["fig8"], "A100 SXM 40GB")
    draw_prefill(axes[1, 0], fa3, "H100 SXM 80GB (FA3 vs FA3)")
    draw_prefill(axes[1, 1], data["a100"]["fig8"], "A100 SXM 40GB (FA2 vs FA2)")

    h_dec, l_dec = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_dec, l_dec, loc="upper center", bbox_to_anchor=(0.54, 0.53), ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=6.8, columnspacing=0.9, handletextpad=0.4)
    h_pre, l_pre = axes[1, 0].get_legend_handles_labels()
    fig.legend(h_pre, l_pre, loc="lower center", bbox_to_anchor=(0.54, 0.01), ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=7.8)

    out = OUT_DIR / "repro_dynamism.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


# ==============================================================================
# 3. repro_composable.png — Exact Twin of Paper Figure 10 (Real Llama-3.1-8B + ShareGPT + CUDAGraph)
# ==============================================================================
def plot_fig10_composable():
    raw = json.loads((RES_DIR / "fig10_paper_env.json").read_text())
    data = raw["parallel_gen"]
    ns = [1, 2, 4, 8, 16, 32, 64]

    itl_c = np.array([data[str(n)]["itl_composable_ms"] for n in ns])
    itl_s = np.array([data[str(n)]["itl_single_ms"] for n in ns])
    itl_p = [data[str(n)]["itl_improvement_pct"] for n in ns]

    ttft_c = np.array([data[str(n)]["ttft_composable_ms"] for n in ns])
    ttft_s = np.array([data[str(n)]["ttft_single_ms"] for n in ns])
    ttft_p = [data[str(n)]["ttft_improvement_pct"] for n in ns]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.8, 5.5), dpi=300)
    fig.subplots_adjust(hspace=0.44, left=0.16, right=0.80, top=0.90, bottom=0.10)
    fig.suptitle("Reproduced: Llama-3.1-8B + ShareGPT (bs=16, CUDAGraph, FI 0.2.0)", fontsize=9.2, fontweight="bold", y=0.975)

    cmap = plt.get_cmap("viridis")
    norm = LogNorm(vmin=1, vmax=64)

    def draw_panel(ax, cx, sy, pcts, xlabel, ylabel, title_txt, lims, n_offsets, p_offsets):
        ax.set_xscale("log")
        ax.set_yscale("log")
        lo, hi = lims
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="#64748B", linewidth=1.1, zorder=1)
        sc = ax.scatter(cx, sy, c=ns, cmap=cmap, norm=norm, s=46, edgecolors="none", zorder=3)
        for i, n in enumerate(ns):
            dx_n, dy_n = n_offsets[i]
            dx_p, dy_p = p_offsets[i]
            ax.annotate(
                f"{n}", (cx[i], sy[i]), xytext=(dx_n, dy_n),
                textcoords="offset points", fontsize=8.8, fontweight="medium", color=BLACK,
            )
            ax.annotate(
                f"{pcts[i]:+.1f}%", (cx[i], sy[i]), xytext=(dx_p, dy_p),
                textcoords="offset points", fontsize=7.6, color="#DC2626",
            )
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(xlabel, fontsize=8.8)
        ax.set_ylabel(ylabel, fontsize=8.8)
        ax.set_title(title_txt, fontsize=9.6, pad=5)
        ax.grid(True, which="major", linestyle="--", color="#94A3B8", linewidth=0.6, alpha=0.8)
        ax.set_axisbelow(True)
        return sc

    # n = [1, 2, 4, 8, 16, 32, 64]
    itl_n_off = [(-16, -12), (8, -15), (10, -2), (-14, 7), (-18, 5), (-17, 5), (-17, 5)]
    itl_p_off = [(-50, -12), (20, -15), (20, -2), (-42, 18), (7, -9), (7, -9), (7, -9)]
    sc1 = draw_panel(
        ax1, itl_c, itl_s, itl_p,
        "Composable Formats ITL (ms)", "Single Format ITL (ms)",
        "Llama 3.1 8B Instruct (1×H100) — ITL",
        (4.8, 65.0), itl_n_off, itl_p_off,
    )

    ttft_n_off = [(-14, 5), (-14, 5), (-14, 5), (-14, 5), (-16, 5), (-16, 5), (-16, 5)]
    ttft_p_off = [(7, -10), (7, -10), (7, -10), (7, -10), (7, -10), (7, -11), (-12, -16)]
    sc2 = draw_panel(
        ax2, ttft_c, ttft_s, ttft_p,
        "Composable Formats TTFT (ms)", "Single Format TTFT (ms)",
        "Llama 3.1 8B Instruct (1×H100) — TTFT",
        (6.2, 850.0), ttft_n_off, ttft_p_off,
    )

    for sc, ax in [(sc1, ax1), (sc2, ax2)]:
        pos = ax.get_position()
        cax = fig.add_axes([0.84, pos.y0, 0.032, pos.height])
        cb = fig.colorbar(sc, cax=cax)
        cb.locator = FixedLocator(ns)
        cb.formatter = FixedFormatter([str(n) for n in ns])
        cb.minorticks_off()
        cb.update_ticks()
        cb.ax.tick_params(labelsize=8.0)
        cb.set_label("Parallel Degree (n)", fontsize=8.4)

    out = OUT_DIR / "repro_composable.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


# ==============================================================================
# 4. repro_custom.png — Exact 2x2 Twin of Paper Figure 9 (H100 + A100 40GB)
# ==============================================================================
def plot_fig9_custom():
    data = json.loads((RES_DIR / "fig8_fig9_paper_env.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(6.3, 5.5), dpi=300)
    fig.subplots_adjust(hspace=0.70, wspace=0.25, left=0.10, right=0.98, top=0.90, bottom=0.14)
    fig.suptitle("Reproduced: Streaming-LLM Vicuna-13B (MT-Bench) + Kernel BW (FI 0.2.0)", fontsize=9.1, fontweight="bold", y=0.975)

    def draw_top_line(ax, tdata, title_txt):
        recents = ["1000", "2000", "4000"]
        xr = np.arange(len(recents))
        y_fi = [tdata[r]["flashinfer_fused_ms"] for r in recents]
        y_fa = [tdata[r]["fa_unfused_ms"] for r in recents]
        y_or = [tdata[r]["original_ms"] for r in recents]

        ax.plot(xr, y_fi, marker="x", linestyle="-",  color=NAVY,     linewidth=2.0, markersize=6.0, label="FlashInfer (fused RoPE)")
        ax.plot(xr, y_fa, marker="o", linestyle=":",  color=MED_BLUE, linewidth=1.9, markersize=5.0, label="FA (Unfused RoPE)")
        ax.plot(xr, y_or, marker="*", linestyle="--", color=SKY,      linewidth=2.0, markersize=7.0, label="Original Implementation")

        lbl_bg = dict(facecolor="#FFFFFF", edgecolor="none", pad=0.45, alpha=0.85)
        for i in range(len(recents)):
            ax.text(xr[i], y_fi[i] - 2.2, f"{y_fi[i]:.1f}", ha="center", va="top",    fontsize=7.5, color=NAVY, bbox=lbl_bg)
            fa_x = xr[i] + (0.14 if i == 0 else 0.0)
            ax.text(fa_x,  y_fa[i] + 0.9, f"{y_fa[i]:.1f}", ha="center", va="bottom", fontsize=7.5, color=MED_BLUE, bbox=lbl_bg)
            ax.text(xr[i], y_or[i] + 1.9, f"{y_or[i]:.1f}", ha="center", va="bottom", fontsize=7.5, color=BLACK, bbox=lbl_bg)

        ax.set_title(title_txt, fontsize=9.0, pad=5)
        ax.set_ylabel("Inter-Token Latency (ms)", fontsize=8.0)
        ax.set_xlabel("Recent Size (tokens)", fontsize=7.8)
        ax.set_xticks(xr)
        ax.set_xticklabels(recents, fontsize=8.2)
        ax.set_xlim(-0.28, 2.28)
        ax.set_ylim(4, 56)
        ax.set_yticks([10, 20, 30, 40, 50])
        ax.tick_params(labelsize=7.6)
        ax.grid(True, linestyle="--", color=GRID, linewidth=0.65, alpha=0.8)
        ax.set_axisbelow(True)

    def draw_bot_bars(ax, kdata, title_txt):
        seqs = ["255", "2000"]
        xs = np.arange(len(seqs))
        w = 0.18
        mha_fi = [kdata[s]["MHA"]["fused_bw_pct"] for s in seqs]
        mha_fa = [kdata[s]["MHA"]["unfused_fa_bw_pct"] for s in seqs]
        gqa_fi = [kdata[s]["GQA-4"]["fused_bw_pct"] for s in seqs]
        gqa_fa = [kdata[s]["GQA-4"]["unfused_fa_bw_pct"] for s in seqs]

        b1 = ax.bar(xs - 1.5 * w, mha_fi, w, color=SKY,  edgecolor=BLACK,     linewidth=0.75, hatch="///", label="FlashInfer(MHA)")
        b2 = ax.bar(xs - 0.5 * w, mha_fa, w, color=SKY,  edgecolor=BLACK,     linewidth=0.75,              label="FlashAttention(MHA)")
        b3 = ax.bar(xs + 0.5 * w, gqa_fi, w, color=NAVY, edgecolor="#FFFFFF", linewidth=0.75, hatch="///", label="FlashInfer(GQA)")
        ax.bar(xs + 0.5 * w, gqa_fi, w, color="none", edgecolor=BLACK, linewidth=0.75)
        b4 = ax.bar(xs + 1.5 * w, gqa_fa, w, color=NAVY, edgecolor=BLACK,     linewidth=0.75,              label="FlashAttention(GQA)")

        for bars, vals in [(b1, mha_fi), (b2, mha_fa), (b3, gqa_fi), (b4, gqa_fa)]:
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{int(round(v))}", ha="center", va="bottom", fontsize=7.5, rotation=60)

        ax.set_title(title_txt, fontsize=9.0, pad=5)
        ax.set_ylabel("Bandwidth Utilization (%)", fontsize=8.0)
        ax.set_xlabel("Sequence Length Distribution", fontsize=7.8)
        ax.set_xticks(xs)
        ax.set_xticklabels(seqs, fontsize=8.2)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.tick_params(labelsize=7.6)
        style_bar_axis(ax)

    draw_top_line(axes[0, 0], data["h100"]["fig9_top"],    "H100 SXM 80GB")
    draw_top_line(axes[0, 1], data["a100"]["fig9_top"],    "A100 SXM 40GB")
    draw_bot_bars(axes[1, 0], data["h100"]["fig9_bottom"], "H100 SXM 80GB")
    draw_bot_bars(axes[1, 1], data["a100"]["fig9_bottom"], "A100 SXM 40GB")

    h_top, l_top = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_top, l_top, loc="upper center", bbox_to_anchor=(0.54, 0.525), ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=7.0, columnspacing=0.9)
    h_bot, l_bot = axes[1, 0].get_legend_handles_labels()
    fig.legend(h_bot, l_bot, loc="lower center", bbox_to_anchor=(0.54, 0.01), ncol=4, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=6.6, columnspacing=0.6, handletextpad=0.35)

    out = OUT_DIR / "repro_custom.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_fig7_e2e()
    plot_fig8_dynamism()
    plot_fig10_composable()
    plot_fig9_custom()
    if DECK_DIR.is_dir():
        import shutil
        for png in OUT_DIR.glob("repro_*.png"):
            shutil.copy2(png, DECK_DIR / png.name)
