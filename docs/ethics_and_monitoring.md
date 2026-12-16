# Ethics, Operational Risk, Monitoring and Maintenance

Context: an RL policy that schedules energy input to a system with delayed payoff (motor ramp-up,
battery charge/discharge, storage dispatch). MountainCar is a simulator stand-in; the learned
policy is **not** directly deployable to real equipment.

## Part A — Monitoring and maintenance

### Production metrics
| Metric | Definition (per control cycle = "episode") | Reference from this project | Alert rule (example) |
|---|---|---|---|
| Success rate | cycles reaching the target state within the time budget | 100 % on 500 test start states | rolling 200-cycle rate < 95 % |
| Mean cycle length | steps (≈ time / energy) to reach target | 129.8 steps (deployed Q-table) | > 15 % above reference (≈ 149 steps) for 2 windows |
| Reward trend | rolling mean reward | −129.8 | downward slope over 3 consecutive windows |
| Arrival velocity / overshoot | speed when the target is reached | mean 0.032 (max 0.033) | above an engineering limit set by the asset owner |
| Out-of-support states | share of observed states falling in Q-table cells never visited in training | 102 of 400 cells never visited | > 1 % of states per shift |
| Model agreement | Q-table vs. PyTorch policy choosing the same action | 90.1 % on test states | drop > 5 points vs. reference |
| Action oscillation | action switches per 100 steps | measured at commissioning | sudden doubling |
| Safety-layer interventions | commands clipped or vetoed by the safety layer | 0 in simulation | any increase → investigation |

### Detecting degradation
1. Compare rolling production metrics to the commissioning reference (statistical control chart).
2. Detect input drift: distribution of start states and velocities vs. training (e.g. KS test), and the
   out-of-support rate above — the table only "knows" 298 of its 400 cells.
3. Cross-check the two policy representations: rising disagreement signals states the training never covered.

### When to retrain
* Scheduled: re-validate monthly against fresh logged data; retrain only if validation degrades.
* Triggered: alert rule fires for 2 consecutive windows, the asset is modified (new motor, battery ageing,
  new tariff), or the simulator is recalibrated.
* Always **offline**: retrain in the (recalibrated) simulator, pass the validation gate, run in shadow mode,
  then canary rollout. No exploration on the live asset.

### If behaviour becomes unstable
1. Safety layer clips or vetoes unsafe commands immediately (hard constraints, independent of the policy).
2. Automatic fallback to the deterministic rule-based controller (here: "push in the direction of
   velocity", which solved 100 % of test cases) and an operator alarm.
3. Roll back to the last approved policy version (all policies are versioned files with a model card).
4. Root-cause analysis on logged trajectories; the failing cases become regression tests for the next release.

### Human supervision
Operators see a dashboard of the metrics above, can switch AUTO ↔ MANUAL at any time, and approve every
policy release. Overrides are logged and reviewed.

## Part B — Ethics and operational risk

### 1. Reward hacking
* **Risk:** the agent optimises the reward literally, not the operator's intent.
* **Example (observed here):** the reward only counts steps, so the agent ignores how fast it arrives. The
  deployed policy reaches the goal at a mean velocity of 0.032 (45 % of the maximum speed); the faster
  velocity rule arrives at 0.045. In a battery system the analogue is reaching the target charge quickly
  by charging at a rate that overheats cells or shortens their life.
* **Consequences:** equipment wear, safety incidents, hidden costs that never appear in the KPI.
* **Mitigation:** encode the real objective (energy, wear, temperature) as costs or hard constraints
  (constrained MDP); monitor un-rewarded side effects such as arrival speed; review learned behaviour with
  domain experts before release.

### 2. Unsafe exploration
* **Risk:** ε-greedy learning tries random actions.
* **Example (measured here):** every run needed about 2,700 failed episodes (~540,000 steps) before its first
  success, and ~1.79 million steps in total. On a real machine this is thousands of failed, possibly
  damaging, start-ups.
* **Consequences:** physical damage, downtime, unsafe states for staff.
* **Mitigation:** learn only in simulation / digital twin; no online exploration on the asset; action
  shielding (safe action set); conservative offline RL from logged data if real data are used.

### 3. Operational failures
* **Risk:** the deployed policy meets conditions it was never trained for.
* **Examples:** sensor drift or failure (wrong velocity reading), actuator saturation, communication latency,
  sim-to-real gap (different friction or mass). For never-visited Q-table cells the greedy action is an
  arbitrary tie-break (push left).
* **Consequences:** missed targets, oscillation, wasted energy, cascading plant stoppage.
* **Mitigation:** input validation and range checks, watchdog timer, out-of-support detection,
  rule-based fallback, simulator recalibration, staged rollout (shadow → canary → full).

### 4. Human override mechanisms
* **Risk:** an autonomous controller that people cannot stop, or are slow to stop.
* **Example:** an operator sees overheating during a fast charge but the policy keeps commanding current.
* **Consequences:** harm to people and assets; loss of trust; regulatory and liability exposure.
* **Mitigation:** hardware emergency stop independent of the software; AUTO/MANUAL mode switch; policy runs
  first in advisory/shadow mode; clear accountability for releases; all overrides logged and fed into
  the retraining review. Human authority always takes precedence over the policy.
