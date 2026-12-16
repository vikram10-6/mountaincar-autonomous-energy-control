# Speaker Script — MountainCar Autonomous Energy Control

Presenter: Vikram Surendar (100007373) · SRH University · Project 1

Target duration: **10 min 50 s** (hard limit 12 min). Script length: 1312 words (≈ 9.4 min at 140 words/min).

## Timing plan

| # | Slide | Target | Cumulative |
|---|---|---|---|
| 1 | Title and project overview | 0:45 | 0:45 |
| 2 | Real-world use case | 1:00 | 1:45 |
| 3 | RL formulation | 1:10 | 2:55 |
| 4 | Algorithm and methodology | 1:15 | 4:10 |
| 5 | Training and experimental setup | 0:50 | 5:00 |
| 6 | Actual results and learning curve | 1:15 | 6:15 |
| 7 | Learned behaviour and interpretation | 1:00 | 7:15 |
| 8 | System architecture and deployment | 1:15 | 8:30 |
| 9 | Monitoring, ethics and risks | 1:30 | 10:00 |
| 10 | Conclusion and limitations | 0:50 | 10:50 |

Tips: pause after the delayed-reward point (slide 2) and before the honest finding (slide 6). If running late, shorten slide 5 to one sentence; never skip slides 8–9 (system thinking is the main assessment criterion).

## Full script

### Slide 1 — Title and project overview (0:45)

Good morning. My name is Vikram Surendar, and this is my individual project: autonomous energy control with reinforcement learning.
The picture is MountainCar: a car whose engine is too weak to drive straight up the hill. The only way to reach the flag is to drive away from it first, build momentum, and then climb.
In the next ten minutes I will show how a simple Q-learning agent learned that strategy, what I actually measured, and, as the assignment emphasises, how such an agent would be deployed, monitored and governed in a real energy system.

### Slide 2 — Real-world use case (1:00)

Why does a toy car matter for energy control? Because this structure is common in industry.
The car stands for any asset whose state we change with limited power: a motor bringing a heavy load up to speed, a battery's state of charge, or an energy storage system. The hill is the operational target we cannot reach by brute force: rated speed, or a full battery before the evening peak.
The key property is delayed reward. The correct first move, driving away from the goal, looks wrong in the short term and only pays off later. It is like charging storage when energy is cheap: the value appears at the end of the cycle. A controller that judges every step in isolation never finds this strategy, and that is exactly the problem reinforcement learning is built for.

### Slide 3 — RL formulation (1:10)

Here is the RL problem, side by side with its real-system meaning. The agent is the controller. The environment is the Gymnasium MountainCar-v0 simulator; in practice, a digital twin. The state is position and velocity; in a plant, sensor readings. There are three actions, push left, no push and push right, which map to actuator commands. An episode is one climb attempt of at most 200 steps, which maps to one control cycle.
The reward is the important part: minus one for every step, and nothing else. I did not add any reward shaping. So until the agent reaches the flag for the first time, every episode looks identical, minus 200, with no hint which direction is better. In my runs, the first success came only after about 2,700 episodes. That sparse, delayed reward is what makes the problem hard, and also what makes it realistic.

### Slide 4 — Algorithm and methodology (1:15)

Following the assignment's advice to keep the model simple, I used tabular Q-learning. The continuous state is cut into a 20 by 20 grid, so the table has 1,200 values: for every cell and action, how good it is in the long run.
Three settings control learning. Exploration is epsilon-greedy: epsilon starts at 1, fully random, and decays to 0.01 over the first half of training. The table starts at zero, which is optimistic because every real return is negative, so untried actions look attractive. The learning rate alpha is 0.1, and the discount factor gamma is 0.99, an effective horizon of about 100 steps, long enough to value a distant goal.
On the right is the methodology. Separate seed ranges work like data splits: training seeds, 100 validation start states for every decision, and 500 test start states used only once, at the end.
And PyTorch: the Q-learning itself is NumPy, and I do not claim otherwise. PyTorch has one clear job: distilling the learned table into a small neural network for edge deployment.

### Slide 5 — Training and experimental setup (0:50)

The setup: five independent training runs of 10,000 episodes each, about 1.8 million simulator steps and about 42 seconds of CPU time per run.
Before that, a deliberately small selection: three candidates, compared only on validation. All three solved every validation episode; the two 20 by 20 versions were practically tied, and the 40 by 40 grid was slower, because it has four times as many states to explore.
For comparison I evaluated three non-learning controllers on the same test start states: a random policy, a naive always-push-right controller, and a one-line physics rule.

### Slide 6 — Actual results and learning curve (1:15)

These are the actual results. On the left, the learning curve over five seeds. For roughly 2,700 episodes it is flat at minus 200: the agent has not found the goal yet. Once it does, the value propagates backwards and performance climbs.
On the held-out test, all five trained agents reached the goal in 100 percent of 500 episodes, averaging 133.9 steps, plus or minus 4.6 across seeds. The random policy: zero percent. Always pushing right: also zero. The direct approach simply does not work.
And one honest result: the physics rule, push in the direction you are moving, needed only 119.4 steps, faster than the deployed table at 129.8. On a toy problem, a domain expert can beat a coarse learner. I do not hide that; I use the rule in the design as a safe fallback controller.

### Slide 7 — Learned behaviour and interpretation (1:00)

What did the agent actually learn? On the left is one test episode. The car rocks gently, then deliberately drives left to about minus 1.07, high on the opposite slope, and releases that energy for the final climb.
On the right is the learned action map: blue is push right, orange push left. Broadly, the agent pushes in the direction it is already moving. It rediscovered the energy-pumping principle without being told any physics.
Two details matter for deployment. The white cells were never visited in training, 102 of 400, so there the action is effectively arbitrary. And the PyTorch network trained to imitate the table agreed with it on 90% of test states, yet also solved every test episode, in 123.7 steps.

### Slide 8 — System architecture and deployment (1:15)

Now the system around the model. Training happens offline, in the simulator, on a cloud or on-premises server, never on the real asset. The result is a versioned policy: the Q-table and the TorchScript network, with their metrics. Only an approved release is deployed.
Inference runs at the edge, next to the equipment, because control must not depend on a network connection. On my machine one decision took about 5 microseconds for the table and 24 for the network, far below typical control cycles.
The policy never drives actuators directly. Every command passes a safety layer with hard limits, interlocks and the fallback rule. Updates are offline and gated: monthly re-validation, retraining only on a trigger, then shadow mode, canary and full rollout. No online learning on live equipment.

### Slide 9 — Monitoring, ethics and risks (1:30)

Monitoring turns the evaluation metrics into production KPIs: success rate, cycle length, reward trend, and out-of-support states, meaning how often the plant visits cells the table never saw. If success falls below 95 percent, or cycle length rises 15 percent for two windows, we alert and retrain offline. If behaviour becomes unstable, the safety layer clips commands, the controller falls back to the rule, an operator is alarmed, and we roll back to the last approved version.
Four risk areas. Reward hacking, which we actually observed: the reward only counts steps, so the agent ignores how fast it hits the goal. In a battery that is like charging fast enough to overheat cells. Unsafe exploration: the agent needed roughly 540,000 failed steps before its first success, so learning stays in simulation. Operational failures, like sensor faults or unvisited states, are handled by input checks, out-of-support detection and the fallback. And human override: a hardware emergency stop, an auto-manual switch, and shadow mode before any autonomy.

### Slide 10 — Conclusion and limitations (0:50)

To conclude. A simple Q-learning agent learned, from a sparse and delayed reward, to solve every held-out case where random and greedy controllers never succeed. It learned the core idea of delayed payoff: invest energy first, collect later.
The limitations are clear: this is a toy simulator, the policy is not deployable, a simple rule was faster, and tuning was minimal.
But the main lesson is the assignment's own: the model is the easy part. Value in real energy systems comes from the system around it: simulation-first training, validation gates, edge deployment behind a safety layer, monitoring, and humans in control. Thank you. I am happy to take questions.

## Likely questions (short answers)

- **Why not DQN?** The assignment allows Q-learning or DQN and values a simple agent with strong system thinking; the 2-D state is handled well by a table. DQN was optional bonus work and was not attempted.
- **Where exactly is PyTorch used?** Only to distil the learned Q-table into a 1,251-parameter MLP (supervised), exported as TorchScript. The RL itself is NumPy.
- **Why is the rule better than RL?** The toy problem is fully understood; a domain rule fits it almost perfectly. RL pays off where no such rule exists or objectives are multi-dimensional.
- **How do you know there is no test leakage?** Disjoint seed ranges (unit-tested); all decisions used validation seeds; test seeds were evaluated once at the end.
- **Why did the MLP do better than the table it imitates?** Observed (123.7 vs 129.8 steps); likely smoothing of the blocky table, but not tested further.
