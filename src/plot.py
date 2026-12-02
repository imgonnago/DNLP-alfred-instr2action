"""보고서용 그래프

1) fig_training.png : Transformer 학습 곡선 (B, C)
   - 왼쪽: 에폭별 train loss
   - 오른쪽: 에폭별 valid 행동 정확도 (+ HMM valid 기준선)
   두 지표는 단위가 달라서 축 하나에 겹치지 않고 패널을 나눈다.

2) fig_compare.png : A/B/C test 결과 비교 (묶음 막대)

실행 (저장소 루트):
    python -m src.plot --chunks 1 4
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import to_rgb
import matplotlib.patheffects as pe

from src.utils import resolve

# 범주 색: 고정 순서 (A, B, C)
# 지정 색: rgb(151,206,251), rgb(193,251,151), rgb(209,188,250)
COLORS = {"A": "#97cefb", "B": "#c1fb97", "C": "#d1bcfa"}
# 지정 색이 흰 배경 대비 1.2~1.7:1로 옅어서, 같은 색상의 진한 톤을 테두리로 쓴다
EDGES = {k: tuple(c * 0.55 for c in to_rgb(v)) for k, v in COLORS.items()}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_training(chunks, out_path):
    hmm_valid = load_json(resolve("outputs/hmm/hmm_valid.json"))["best_valid"]["step_acc"]

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 3.8))
    for name, k in zip(["B", "C"], chunks):
        hist = load_json(resolve(f"outputs/transformer/transformer_k{k}_valid.json"))["history"]
        ep = [h["epoch"] + 1 for h in hist]
        label = f"{name} (chunk={k})"
        outline = [pe.Stroke(linewidth=2.5, foreground=EDGES[name]), pe.Normal()]
        ax_loss.plot(ep, [h["loss"] for h in hist], color=COLORS[name], lw=1.5,
                     path_effects=outline, label=label)
        acc = [h["step_acc"] * 100 for h in hist]
        ax_acc.plot(ep, acc, color=COLORS[name], lw=1.5, path_effects=outline, label=label)
        best = max(range(len(acc)), key=acc.__getitem__)          # 저장된 best 에폭 표시
        ax_acc.plot(ep[best], acc[best], "o", ms=8, color=COLORS[name],
                    markeredgecolor=EDGES[name], markeredgewidth=1.5, zorder=3)

    ax_acc.axhline(hmm_valid * 100, color=EDGES["A"], lw=1.5, ls="--",
                   label=f"A: HMM (valid {hmm_valid*100:.1f}%)")

    ax_loss.set_title("Train loss", loc="left", color=TEXT, fontsize=11)
    ax_acc.set_title("Valid step accuracy (%)  ● = saved epoch", loc="left", color=TEXT, fontsize=11)
    for ax in (ax_loss, ax_acc):
        style(ax)
        ax.set_xlabel("epoch", color=TEXT2, fontsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print("saved:", out_path)


def plot_compare(chunks, out_path):
    runs = {
        "A: HMM": ("A", resolve("outputs/hmm/test_metrics.json")),
        f"B: Transformer (chunk={chunks[0]})": ("B", resolve(f"outputs/transformer/test_metrics_k{chunks[0]}.json")),
        f"C: Transformer (chunk={chunks[1]})": ("C", resolve(f"outputs/transformer/test_metrics_k{chunks[1]}.json")),
    }
    metrics = [("step_acc", "Step accuracy"), ("seq_exact", "Sequence exact match"),
               ("oov_sent_acc", "OOV-sentence accuracy")]

    fig, ax = plt.subplots(figsize=(9, 4))
    n, width = len(runs), 0.26
    for i, (label, (key, path)) in enumerate(runs.items()):
        m = load_json(path)
        xs = [j + (i - (n - 1) / 2) * (width + 0.02) for j in range(len(metrics))]   # 막대 사이 간격
        vals = [m[k] * 100 for k, _ in metrics]
        bars = ax.bar(xs, vals, width, color=COLORS[key], edgecolor=EDGES[key],
                      linewidth=1.2, label=label)
        for b, v in zip(bars, vals):                                                   # 값 라벨
            ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=8, color=TEXT)

    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([t for _, t in metrics], color=TEXT, fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_ylabel("%", color=TEXT2, fontsize=9)
    ax.set_title("Test results (valid_unseen, 815 samples)", loc="left", color=TEXT, fontsize=11)
    style(ax)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.12), labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print("saved:", out_path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--chunks", type=int, nargs=2, default=[1, 4], help="B, C의 chunk_size")
    args = p.parse_args()
    out = resolve("outputs/figures")
    out.mkdir(parents=True, exist_ok=True)
    plot_training(args.chunks, out / "fig_training.png")
    plot_compare(args.chunks, out / "fig_compare.png")


if __name__ == "__main__":
    main()