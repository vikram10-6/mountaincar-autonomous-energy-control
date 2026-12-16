"""Reproducible figures, generated only from files in outputs/metrics and outputs/models.

Usage:  python -m src.plots
"""

from __future__ import annotations

import argparse
import glob

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

from src.agent import QLearningAgent
from src.environment import StateDiscretizer, make_env
from src.utils import METRICS_DIR, MODELS_DIR, PLOTS_DIR, PROJECT_ROOT, ensure_output_dirs, load_json, moving_average

# Palette (validated reference categorical slots, light mode) and text inks
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"
GRAY, TEXT, TEXT2, GRID = "#9a9a9a", "#191919", "#666666", "#e6e6e6"
WINDOW = 100

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.titleweight": "bold",
    "axes.titlesize": 12, "axes.titlecolor": TEXT, "figure.dpi": 100, "savefig.dpi": 200,
    "legend.frameon": False, "axes.axisbelow": True,
})


def _final_runs():
    return [load_json(p) for p in sorted(glob.glob(str(METRICS_DIR / "runs" / "final_*.json")))]


def _save(fig, name):
    fig.savefig(PLOTS_DIR / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_learning_curve(runs, test):
    rewards = np.array([moving_average(r["episode_rewards"], WINDOW) for r in runs])
    episodes = np.arange(1, rewards.shape[1] + 1)
    mean, low, high = rewards.mean(0), rewards.min(0), rewards.max(0)
    random_reward = test["policies"]["random"]["mean_reward"]

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.fill_between(episodes, low, high, color=BLUE, alpha=0.18, linewidth=0, label=f"Range across {len(runs)} seeds")
    ax.plot(episodes, mean, color=BLUE, linewidth=2, label=f"Q-learning (mean of {len(runs)} seeds, {WINDOW}-episode moving avg.)")
    ax.axhline(random_reward, color=ORANGE, linewidth=2, linestyle="--", label=f"Random policy (test mean {random_reward:.0f})")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Episode reward (= minus steps)")
    ax.set_title("Learning curve: reward per training episode")
    ax.set_ylim(-205, -95)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), fontsize=9)
    ax.text(episodes[-1], mean[-1] + 4, f"{mean[-1]:.0f}", color=TEXT, ha="right", va="bottom", fontsize=9)
    ax.text(0.01, 0.97, "Exploration rate ε decays 1.0 → 0.01 over the first half of training",
            transform=ax.transAxes, fontsize=8.5, color=TEXT2, va="top")
    _save(fig, "learning_curve.png")


def plot_success_curve(runs):
    success = np.array([moving_average(r["episode_successes"], WINDOW) for r in runs])
    episodes = np.arange(1, success.shape[1] + 1)
    val_eps = [v["episode"] for v in runs[0]["validation_history"]]
    val = np.array([[v["success_rate"] for v in r["validation_history"]] for r in runs])

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.fill_between(episodes, success.min(0), success.max(0), color=BLUE, alpha=0.18, linewidth=0)
    ax.plot(episodes, success.mean(0), color=BLUE, linewidth=2, label="Training episodes (ε-greedy, moving avg.)")
    ax.errorbar(val_eps, val.mean(0), yerr=[val.mean(0) - val.min(0), val.max(0) - val.mean(0)], color=GREEN,
                marker="o", markersize=6, linewidth=2, capsize=3, elinewidth=1.0, markeredgecolor="white", markeredgewidth=1.5,
                label="Greedy policy on 100 validation start states")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Success rate (goal reached in ≤ 200 steps)")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("Success rate during training")
    ax.legend(loc="lower right", fontsize=9)
    _save(fig, "success_rate_curve.png")


def plot_test_comparison(test):
    order = [
        ("random", "Random policy", ORANGE),
        ("always_right", "Always push right", GRAY),
        ("energy_pump_heuristic", "Rule: push with velocity", AQUA),
        ("q_learning_deployed", "Q-learning (deployed table)", BLUE),
        ("pytorch_distilled_policy", "PyTorch distilled MLP", VIOLET),
    ]
    order = [o for o in order if o[0] in test["policies"]]
    labels = [o[1] for o in order]
    colors = [o[2] for o in order]
    success = [test["policies"][o[0]]["success_rate"] * 100 for o in order]
    length = [test["policies"][o[0]]["mean_length"] for o in order]
    y = np.arange(len(order))[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, values, title, fmt, xmax in (
        (axes[0], success, "Success rate on test start states (%)", "{:.1f}%", 118),
        (axes[1], length, "Mean steps per episode (lower is better)", "{:.1f}", 235),
    ):
        ax.barh(y, values, color=colors, height=0.6)
        for yi, v in zip(y, values):
            ax.text(v + xmax * 0.01, yi, fmt.format(v), va="center", fontsize=9, color=TEXT)
        ax.set_xlim(0, xmax)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", visible=False)
    axes[1].axvline(200, color=TEXT2, linewidth=1, linestyle=":")
    axes[1].text(201, y[-1] - 0.45, "time limit", fontsize=8, color=TEXT2)
    axes[0].set_yticks(y, labels)
    fig.suptitle(f"Held-out test evaluation ({test['n_test_episodes']} episodes, identical start states for every policy)",
                 fontsize=11, color=TEXT2, y=1.02)
    _save(fig, "test_comparison.png")


def plot_policy_map(summary, test):
    env = make_env()
    bins = (summary["discretization"]["position_bins"], summary["discretization"]["velocity_bins"])
    disc = StateDiscretizer.from_env(env, bins)
    agent = QLearningAgent.load(MODELS_DIR / "q_table_deployed.npz")
    greedy = agent.q_table.argmax(-1).astype(float)
    visited = agent.visit_counts.sum(-1) > 0
    greedy[~visited] = np.nan
    value = agent.q_table.max(-1)
    value[~visited] = np.nan
    extent = [disc.low[0], disc.high[0], disc.low[1], disc.high[1]]
    sample = load_json(METRICS_DIR / "deployed_test_trajectories_sample.json")["episodes"][0]
    traj = np.array(sample["trajectory"])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    cmap = ListedColormap([ORANGE, "#d9d9d9", BLUE])
    axes[0].imshow(greedy.T, origin="lower", aspect="auto", extent=extent, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
    axes[0].set_title("Learned greedy action per state")
    axes[0].legend(handles=[Patch(color=ORANGE, label="push left"), Patch(color="#d9d9d9", label="no push"),
                            Patch(color=BLUE, label="push right"), Patch(facecolor="white", edgecolor="#bdbdbd", label="never visited")],
                   loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=8.5)
    im = axes[1].imshow(value.T, origin="lower", aspect="auto", extent=extent, cmap="Blues", interpolation="nearest")
    cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.03)
    cbar.set_label("max Q(s, a)  (higher = closer to goal)", color=TEXT2, fontsize=9)
    axes[1].set_title("Learned state value + one test episode")
    axes[1].plot(traj[:, 0], traj[:, 1], color=TEXT, linewidth=1.6)
    axes[1].plot(traj[0, 0], traj[0, 1], "o", color=YELLOW, markersize=8, markeredgecolor=TEXT, label="start")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8.5)
    for ax in axes:
        ax.axvline(0.5, color=GREEN, linewidth=1.5, linestyle="--")
        ax.text(0.49, disc.low[1] * 0.92, "goal", color=GREEN, fontsize=8, ha="right")
        ax.set_xlabel("Position")
        ax.set_ylabel("Velocity")
        ax.grid(False)
    _save(fig, "policy_map.png")


def plot_trajectory(test):
    sample = load_json(METRICS_DIR / "deployed_test_trajectories_sample.json")["episodes"][0]
    traj = np.array(sample["trajectory"])
    actions = np.array(sample["actions"])
    t = np.arange(len(traj))
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.8), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(t, traj[:, 0], color=BLUE, linewidth=2)
    axes[0].axhline(0.5, color=GREEN, linestyle="--", linewidth=1.5)
    axes[0].text(1, 0.43, "goal (position 0.5)", color=GREEN, fontsize=8.5)
    axes[0].axhline(traj[0, 0], color=TEXT2, linestyle=":", linewidth=1)
    axes[0].text(len(t) - 1, traj[0, 0] + 0.03, "start position", color=TEXT2, fontsize=8.5, ha="right")
    lowest = int(np.argmin(traj[:, 0]))
    axes[0].annotate("backs away from the goal\nto build momentum", (lowest, traj[lowest, 0]), (lowest + 18, -1.05),
                     fontsize=8.5, color=TEXT, arrowprops=dict(arrowstyle="->", color=TEXT2))
    axes[0].set_ylabel("Position")
    axes[0].set_title(f"One held-out test episode (seed {sample['seed']}): goal reached in {sample['length']} steps")
    colours = np.array([ORANGE, "#d9d9d9", BLUE])[actions]
    axes[1].bar(t[1:], np.ones(len(actions)), width=1.0, color=colours, linewidth=0)
    axes[1].set_yticks([])
    axes[1].set_ylabel("Action")
    axes[1].set_xlabel("Time step")
    axes[1].grid(False)
    axes[1].legend(handles=[Patch(color=ORANGE, label="left"), Patch(color="#d9d9d9", label="none"), Patch(color=BLUE, label="right")],
                   loc="upper center", bbox_to_anchor=(0.5, -0.45), ncol=3, fontsize=8.5)
    _save(fig, "test_episode_trajectory.png")


def plot_architecture(path=None):
    """System architecture: Simulator -> Training -> Policy -> Deployment (+ monitoring loop)."""
    fig, ax = plt.subplots(figsize=(12, 5.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0.0, 5.0)
    ax.axis("off")

    def box(x, y, w, h, title, lines, face, edge):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", facecolor=face, edgecolor=edge, linewidth=1.8))
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=11, fontweight="bold", color=TEXT)
        ax.text(x + w / 2, y + h - 0.68, "\n".join(lines), ha="center", va="top", fontsize=8.6, color=TEXT, linespacing=1.45)

    def arrow(x1, y1, x2, y2, label=None, dy=0.15, style="-|>", color=TEXT2, ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=16, color=color, linewidth=1.8, linestyle=ls))
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, label, ha="center", va="bottom", fontsize=8, color=TEXT2)

    # Zones
    ax.add_patch(FancyBboxPatch((0.1, 2.35), 6.0, 2.55, boxstyle="round,pad=0.02,rounding_size=0.15", facecolor="#f4f8fd", edgecolor="#c9daf0", linewidth=1))
    ax.text(0.3, 4.72, "OFFLINE  ·  cloud / on-prem training server", fontsize=9, color=BLUE, fontweight="bold")
    ax.add_patch(FancyBboxPatch((6.35, 2.35), 5.55, 2.55, boxstyle="round,pad=0.02,rounding_size=0.15", facecolor="#f3fbf8", edgecolor="#bfe8dc", linewidth=1))
    ax.text(6.55, 4.72, "ONLINE  ·  edge controller at the plant", fontsize=9, color="#00896d", fontweight="bold")

    box(0.35, 2.6, 1.75, 1.85, "Simulator", ["Gymnasium", "MountainCar-v0", "(digital twin", "of the asset)"], "white", BLUE)
    box(2.4, 2.6, 1.75, 1.85, "Training", ["Tabular", "Q-learning", "ε-greedy, seeds", "validation gate"], "white", BLUE)
    box(4.45, 2.6, 1.5, 1.85, "Policy", ["Q-table (.npz)", "→ PyTorch MLP", "(TorchScript)", "versioned"], "white", VIOLET)
    box(6.6, 2.6, 2.3, 1.85, "Deployment", ["approved release only", "edge inference", "shadow → canary", "→ full rollout"], "white", AQUA)
    box(9.3, 2.6, 2.4, 1.85, "Safety layer", ["actuator limits,", "interlocks, rate", "limits, fallback", "rule controller"], "white", "#ec4647")

    arrow(2.1, 3.5, 2.4, 3.5)
    arrow(4.15, 3.5, 4.45, 3.5)
    arrow(5.95, 3.5, 6.6, 3.5)
    arrow(8.9, 3.5, 9.3, 3.5)

    # Real system + monitoring row
    box(8.1, 0.15, 3.6, 1.65, "Real asset / control system", ["sensors (state) → policy → actuators", "e.g. motor drive, battery inverter"], "white", TEXT2)
    box(3.2, 0.15, 4.4, 1.65, "Monitoring & human oversight", ["success rate, episode length, reward trend,", "constraint violations, drift alarms,", "operator override & rollback"], "white", YELLOW)
    box(0.35, 0.15, 2.4, 1.65, "Retraining trigger", ["degradation or drift", "→ recalibrate simulator", "→ retrain offline"], "white", ORANGE)

    arrow(10.5, 2.6, 10.5, 1.8)
    ax.text(10.6, 2.2, "safe commands", fontsize=7.8, color=TEXT2, va="center")
    arrow(8.1, 0.98, 7.6, 0.98)
    arrow(3.2, 0.98, 2.75, 0.98)
    arrow(1.55, 1.8, 1.55, 2.6, None, color=ORANGE, ls="--")
    ax.text(1.65, 2.13, "logged data\n(weekly / on trigger)", fontsize=7.8, color=TEXT2, va="center")
    arrow(5.4, 1.8, 7.3, 2.6, None, color="#ec4647", ls="--")
    ax.text(6.05, 2.32, "rollback /\noverride", fontsize=7.8, color="#c0392b", ha="right", va="center")

    out = path or (PLOTS_DIR / "system_architecture.png")
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    argparse.ArgumentParser(description="Generate all figures from saved outputs.").parse_args()
    ensure_output_dirs()
    runs = _final_runs()
    test = load_json(METRICS_DIR / "test_results.json")
    summary = load_json(METRICS_DIR / "final_training_summary.json")
    plot_learning_curve(runs, test)
    plot_success_curve(runs)
    plot_test_comparison(test)
    plot_policy_map(summary, test)
    plot_trajectory(test)
    arch = plot_architecture()
    docs_copy = PROJECT_ROOT / "docs" / "system_architecture.png"
    docs_copy.parent.mkdir(exist_ok=True)
    docs_copy.write_bytes(arch.read_bytes())
    print("Figures written to", PLOTS_DIR)


if __name__ == "__main__":
    main()
