"""Illustration of the MountainCar landscape for the slides (schematic; uses the env's height curve)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "presentation" / "assets"
OUT.mkdir(parents=True, exist_ok=True)


def landscape(path, line, fill, car, flag, text, annotate):
    x = np.linspace(-1.2, 0.6, 400)
    y = np.sin(3 * x) * 0.45 + 0.55  # MountainCar height function
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.fill_between(x, 0, y, color=fill, alpha=0.9, linewidth=0)
    ax.plot(x, y, color=line, linewidth=3)
    cx = -0.52
    ax.plot(cx, np.sin(3 * cx) * 0.45 + 0.6, "o", markersize=18, color=car, markeredgecolor="white", markeredgewidth=2)
    ax.plot([0.5, 0.5], [np.sin(1.5) * 0.45 + 0.55, 1.18], color=text, linewidth=2)
    ax.fill([0.5, 0.62, 0.5], [1.18, 1.12, 1.06], color=flag)
    if annotate:
        ax.annotate("", xy=(-1.0, 0.72), xytext=(-0.6, 0.2), arrowprops=dict(arrowstyle="-|>", color=flag, lw=2.5, connectionstyle="arc3,rad=-0.3"))
        ax.annotate("", xy=(0.35, 0.95), xytext=(-0.35, 0.2), arrowprops=dict(arrowstyle="-|>", color=car, lw=2.5, connectionstyle="arc3,rad=0.3"))
        ax.text(-1.17, 1.05, "1  back away:\n   store energy", color=text, fontsize=13, fontweight="bold", va="top")
        ax.text(-0.3, 1.05, "2  release it\n   to climb", color=text, fontsize=13, fontweight="bold", va="top")
        ax.text(0.47, 1.22, "goal", color=text, fontsize=12, ha="right")
    ax.set_xlim(-1.25, 0.68)
    ax.set_ylim(0, 1.3)
    ax.axis("off")
    fig.savefig(path, transparent=True, bbox_inches="tight", dpi=220)
    plt.close(fig)


landscape(OUT / "mountain_dark.png", "#f2a600", "#17384f", "#2e9cf4", "#f2a600", "#ffffff", annotate=False)
landscape(OUT / "mountain_light.png", "#0f2a3d", "#e3ecf3", "#257de0", "#f47230", "#191919", annotate=True)
print("ok")
