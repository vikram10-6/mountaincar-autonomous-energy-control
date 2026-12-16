# Compliance Audit — Assignment "Project 1 — Autonomous Energy Control (MountainCar)"

Each requirement of the four-page assignment brief, and where it is met.

| # | Requirement (brief section) | Status | Evidence |
|---|---|---|---|
| 1 | Use Gymnasium MountainCar-v0 (§ header, §3) | ✅ | `src/environment.py`; test `test_environment_spec_matches_assignment` |
| 2 | Baseline RL agent: Q-learning OR DQN (§3, §6.1) | ✅ Tabular Q-learning | `src/agent.py`, `src/train.py` |
| 3 | Show learning progress: reward curve or success rate (§3, §6.2) | ✅ both | `outputs/plots/learning_curve.png`, `success_rate_curve.png`; report §8; slide 6 |
| 4 | Use PyTorch or TensorFlow (§3) | ✅ scoped and stated honestly | `src/policy_network.py` (Q-table → MLP distillation, TorchScript); report §5.4; slide 4 |
| 5 | Keep model architecture simple (§3) | ✅ | 20×20 table; 2→32→32→3 MLP |
| 6 | DQN optional bonus (§3) | ➖ not attempted (documented) | report §5.4, §15 |
| 7 | RL formulation: agent, environment, state, actions, reward, episode, plus comparison table (§4) | ✅ | report §3 (two tables incl. real-system column); slide 3 |
| 8 | Business interpretation: car, hill, delayed reward, industry (§5) | ✅ | report §2; slide 2 |
| 9 | Algorithm: exploration, learning rate, discount factor (§6.1) | ✅ | report §5.2; slide 4 |
| 10 | Results: learning curve + short behaviour explanation (§6.2) | ✅ | report §7–10; slides 6–7 |
| 11 | End-to-end system diagram Simulator → Training → Policy → Deployment (§7) | ✅ | `docs/system_architecture.png`; report §11; slide 8 |
| 12 | Where training happens, where inference runs, update frequency; edge vs cloud; offline vs online (§7) | ✅ | report §12; slide 8 |
| 13 | Production metrics: success rate, episode length, reward trends (§8) | ✅ | report §13; `docs/ethics_and_monitoring.md`; slide 9 |
| 14 | Degradation detection, when to retrain, unstable behaviour (§8) | ✅ | report §13; slide 9 |
| 15 | Ethics: reward hacking, unsafe exploration, operational failures, human override, each mitigated (§9) | ✅ | report §14; `docs/ethics_and_monitoring.md`; slide 9 |
| 16 | Deliverable: code repository (§10) | ✅ | whole repository, `README.md` |
| 17 | Deliverable: short technical report (§10) | ✅ | `docs/technical_report.pdf` (15 pages incl. title, references and appendix) |
| 18 | Deliverable: learning curve plot (§10) | ✅ | `outputs/plots/learning_curve.png` |
| 19 | Deliverable: system architecture diagram (§10) | ✅ | `docs/system_architecture.png` |
| 20 | Deliverable: ethics & monitoring section (§10) | ✅ | `docs/ethics_and_monitoring.md`; report §13–14 |
| 21 | 10-minute presentation: use case, RL formulation, technical approach, results, deployment & monitoring, ethics (p. 4) | ✅ | `presentation/MountainCar_Presentation.pptx` (10 slides, 10:50 target); `presentation/speaker_notes.md` |
| 22 | Slides focus on applied AI reasoning, not only code (p. 4) | ✅ | no code on any slide |

## Integrity checks performed
* 17 automated tests pass (`python -m pytest -q`).
* Full pipeline run twice from scratch (`./run_all.sh`): all metrics identical apart from wall-clock timings.
* Every number in the report and slides is generated from `outputs/metrics/key_results.json` by
  `scripts/build_report.py` / `scripts/build_presentation.js`, and figures are generated from saved metrics by `src/plots.py`.
* Test seeds (20000–20499) were never used for any training, selection or checkpoint decision; the seed ranges are disjoint (unit-tested).
* Known caveat: arrival velocity and inference latency were added after the first test evaluation. They are
  measurements only and changed no model or selection decision.
