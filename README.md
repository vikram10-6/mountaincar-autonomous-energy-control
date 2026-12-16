# Autonomous Energy Control with Tabular Q-Learning (MountainCar-v0)

**Student:** Vikram Surendar · **Student ID:** 100007373 · **Institution:** SRH University
**Project:** Project 1 — Autonomous Energy Control (MountainCar) · Individual submission

A reinforcement learning controller for Gymnasium `MountainCar-v0`, framed as an autonomous energy-control
problem with **delayed payoff**: an under-powered system must first move *away* from its goal to build
momentum. Following the assignment's guidance, the agent is deliberately simple (tabular Q-learning) and
the emphasis is on correct RL formulation, an honest evaluation, and the end-to-end system: deployment,
monitoring, and ethical/operational risk.

![Learning curve](outputs/plots/learning_curve.png)

## Results (held-out test, 500 start states, seeds 20000–20499)

| Policy | Success rate | Mean steps to goal (lower is better) |
|---|---|---|
| Random policy (baseline) | 0.0 % | 200.00 (time limit) |
| Always push right | 0.0 % | 200.00 (time limit) |
| Rule: push in the direction of velocity (not RL) | 100.0 % | 119.43 |
| **Q-learning, deployed table** | **100.0 %** | **129.82** |
| Q-learning, 5 independent seeds | 100.0 % (all seeds) | 133.92 ± 4.58 |
| PyTorch MLP distilled from the Q-table | 100.0 % | 123.70 |

Episode reward = −(steps), because MountainCar gives −1 per step. Every number comes from
`outputs/metrics/key_results.json`. The hand-written physics rule beats the learned table on this toy task.
The report discusses this openly, and the system design uses the rule as a safety fallback.

![Test comparison](outputs/plots/test_comparison.png)

## Approach

* **Environment:** unmodified `MountainCar-v0` (Gymnasium 1.4.0), sparse reward, no reward shaping.
* **Agent:** tabular Q-learning (NumPy), 20 × 20 state grid × 3 actions, ε-greedy (1.0 → 0.01 over the
  first half of 10,000 episodes), α = 0.1, γ = 0.99, optimistic initialisation Q = 0.
* **Protocol:** disjoint seed ranges for selection training, final training (5 seeds), validation
  (checkpoint and model choice) and test (used once). A small 3-candidate selection uses validation only.
* **PyTorch requirement:** the Q-learning does **not** use PyTorch. PyTorch is used for one scoped task:
  supervised distillation of the learned Q-table into a 2→32→32→3 MLP, exported with TorchScript as an
  edge-deployable policy. This is not RL and not a DQN (DQN was optional and was not attempted).

## System architecture

![System architecture](docs/system_architecture.png)

Training runs offline in the simulator. The versioned policy passes a validation gate, then shadow and canary
rollout. Inference runs at the edge behind an independent safety layer with a rule-based fallback. Monitoring
(success rate, cycle length, reward trend, out-of-support states) triggers offline retraining or rollback.
See `docs/ethics_and_monitoring.md`.

## Reproduce

Requires Python ≥ 3.10. CPU only; about 5 minutes on 2 cores.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
./run_all.sh        # selection + 5-seed training, PyTorch distillation, test evaluation, plots, tests
```

Individual steps (from the repository root):

```bash
python -m src.train --stage all --workers 2   # outputs/models, outputs/metrics/runs, selection & training summaries
python -m src.policy_network                  # PyTorch distilled policy
python -m src.evaluate                        # one-time held-out test + baselines
python -m src.key_results                     # outputs/metrics/key_results.json
python -m src.plots                           # outputs/plots/*.png
python -m pytest -q                           # 17 automated tests
```

On Windows without bash, run the individual steps above. Results are deterministic. Two full from-scratch
runs gave identical metrics; only wall-clock timings differ.

Documents (optional): `./build_docs.sh` rebuilds the PDF report, the executed notebook and the slides. The
slides also need Node.js with `pptxgenjs react react-dom react-icons sharp`.

## Repository structure

```
├── README.md · requirements.txt · LICENSE · .gitignore · PROGRESS.md
├── run_all.sh                 # reproduce all experiments
├── build_docs.sh              # rebuild report, notebook, presentation
├── configs/config.yaml        # every hyperparameter and seed range
├── src/
│   ├── environment.py         # env factory, state discretiser, episode runner
│   ├── agent.py               # tabular Q-learning agent + ε schedule
│   ├── train.py               # hyperparameter selection + multi-seed training
│   ├── baseline.py            # random, always-right, velocity-rule controllers
│   ├── policy_network.py      # PyTorch distillation (TorchScript export)
│   ├── evaluate.py            # held-out test evaluation, latency
│   ├── key_results.py         # single source of every reported number
│   ├── plots.py               # figures + architecture diagram
│   └── utils.py
├── tests/test_agent.py        # 17 pytest tests
├── notebooks/analysis.ipynb   # executed results walkthrough
├── outputs/
│   ├── models/                # q_table_deployed.npz, all checkpoints, PyTorch policy
│   ├── metrics/               # per-episode logs, test results, key_results.json
│   ├── plots/                 # learning curve, success rate, comparison, policy map, trajectory
│   └── logs/                  # training / evaluation logs
├── docs/
│   ├── technical_report.pdf
│   ├── system_architecture.png
│   ├── ethics_and_monitoring.md
│   └── experiment_methodology.md
├── presentation/
│   ├── MountainCar_Presentation.pptx
│   ├── speaker_notes.md       # full script, timing plan, Q&A
│   └── assets/
└── scripts/                   # build_report.py, build_presentation.js, build_notebook.py, make_slide_assets.py
```

## Limitations

MountainCar is a toy simulator, and the learned policy is **not** deployable on real equipment. The 20×20 grid
is coarse (102 of 400 cells were never visited), tuning was minimal, and a simple physics rule was faster. The
deployment, monitoring and risk sections are designs, not implemented infrastructure. See Section 15 of the report.

## References

Main sources: Sutton & Barto (2018); Watkins & Dayan (1992); Towers et al. (2024, Gymnasium);
Paszke et al. (2019, PyTorch); Rusu et al. (2016, policy distillation); Amodei et al. (2016). The full list is in
`docs/technical_report.pdf`.

## License

MIT. See `LICENSE`.
