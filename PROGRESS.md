# PROGRESS — MountainCar Autonomous Energy Control

Status: **COMPLETE** (16 Dec 2026)

## Done
- [x] Repository, `configs/config.yaml`, modular `src/` code
- [x] Tabular Q-learning (NumPy), discretiser, baselines (random, always-right, velocity rule)
- [x] 3-candidate selection on validation seeds → 5-seed final training → deployed table chosen on validation
- [x] PyTorch component: Q-table → MLP distillation, TorchScript export
- [x] One-time held-out test (500 start states), arrival velocity, inference latency
- [x] `outputs/metrics/key_results.json`: single source for every reported number
- [x] Plots + system architecture diagram
- [x] 17 automated tests passing
- [x] Two clean from-scratch runs of `./run_all.sh`: identical metrics (only timings differ)
- [x] docs: methodology, ethics & monitoring, compliance audit, technical report PDF (15 pages)
- [x] Presentation PPTX (10 slides, speaker notes on every slide) + `presentation/speaker_notes.md`
- [x] Executed analysis notebook, README, LICENSE, requirements, .gitignore

## Manual steps left for the student
- [ ] Create the public GitHub repository and push (see the README / final summary)
- [ ] Rehearse the talk with `presentation/speaker_notes.md` (target 10:50, limit 12:00)
- [ ] Submit by email as instructed by the lecturer
