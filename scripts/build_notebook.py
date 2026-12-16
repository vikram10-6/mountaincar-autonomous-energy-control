"""Create and execute notebooks/analysis.ipynb (reads saved outputs only; no retraining)."""
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
cells = [
    nbformat.v4.new_markdown_cell(
        "# MountainCar — Results Analysis\n\nVikram Surendar (100007373) · SRH University · Project 1\n\n"
        "This notebook only **reads** saved experiment outputs (`outputs/metrics`, `outputs/models`). "
        "To regenerate them run `./run_all.sh` from the repository root."),
    nbformat.v4.new_code_cell(
        "import json, sys\nfrom pathlib import Path\nimport numpy as np\nimport matplotlib.pyplot as plt\n"
        "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\nsys.path.insert(0, str(ROOT))\n"
        "from src.utils import moving_average\nM = ROOT / 'outputs' / 'metrics'\nK = json.loads((M / 'key_results.json').read_text())"),
    nbformat.v4.new_markdown_cell("## Held-out test results (500 start states)"),
    nbformat.v4.new_code_cell(
        "print(f\"{'policy':28s}{'success':>9s}{'mean steps':>12s}{'min':>6s}{'max':>6s}\")\n"
        "for name, p in K['test']['policies'].items():\n"
        "    print(f\"{name:28s}{p['success_rate']:9.1%}{p['mean_length']:12.2f}{p['min_length']:6.0f}{p['max_length']:6.0f}\")\n"
        "a = K['test']['q_learning_across_5_seeds']\n"
        "print(f\"\\nQ-learning over 5 seeds: success {a['success_rate']['mean']:.1%}, steps {a['mean_length']['mean']:.2f} ± {a['mean_length']['std']:.2f}\")"),
    nbformat.v4.new_markdown_cell("## Hyperparameter selection (validation only)"),
    nbformat.v4.new_code_cell(
        "for c in K['selection']['candidates']:\n"
        "    print(f\"{c['name']:16s} val success {c['validation_success_rate_mean']:.0%}  val reward {c['validation_mean_reward_mean']:8.2f}\")\n"
        "print('selected:', K['selection']['selected'])"),
    nbformat.v4.new_markdown_cell("## Learning curves (recomputed from per-episode logs)"),
    nbformat.v4.new_code_cell(
        "runs = [json.loads(p.read_text()) for p in sorted((M / 'runs').glob('final_*.json'))]\n"
        "fig, ax = plt.subplots(figsize=(8, 4))\n"
        "for r in runs:\n    ax.plot(moving_average(r['episode_rewards'], 100), linewidth=1, label=f\"seed {r['seed']}\")\n"
        "ax.axhline(K['test']['policies']['random']['mean_reward'], color='tab:orange', linestyle='--', label='random (test)')\n"
        "ax.set(xlabel='episode', ylabel='reward (100-ep moving avg.)', title='Training reward per seed'); ax.legend(fontsize=8); plt.show()"),
    nbformat.v4.new_markdown_cell("## Training milestones per seed"),
    nbformat.v4.new_code_cell("for m in K['training_milestones']:\n    print(m)"),
    nbformat.v4.new_markdown_cell("## PyTorch distilled policy"),
    nbformat.v4.new_code_cell("print(json.dumps(K['pytorch_policy'], indent=1))\nprint('agreement on test states:', K['test']['pytorch_action_agreement_on_test_states'])"),
    nbformat.v4.new_markdown_cell(
        "## Interpretation\n\n* Learning only starts after the first goal is reached (~2,700 episodes): the reward is sparse.\n"
        "* All learned policies solve 100% of held-out start states; random and always-right solve none.\n"
        "* The physics rule 'push with velocity' is faster than the Q-table — a useful, verifiable fallback controller."),
]
nb = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
out = ROOT / "notebooks" / "analysis.ipynb"
nbformat.write(nb, out)
print("wrote", out)
