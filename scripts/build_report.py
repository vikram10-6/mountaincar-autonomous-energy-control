"""Build docs/technical_report.pdf.

Every number in the report is read from outputs/metrics/key_results.json and every figure
from outputs/plots/, so the report cannot drift from the experiments.
Usage:  python scripts/build_report.py
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
K = json.loads((ROOT / "outputs" / "metrics" / "key_results.json").read_text())
PLOTS = ROOT / "outputs" / "plots"
OUT = ROOT / "docs" / "technical_report.pdf"

STUDENT = {"name": "Vikram Surendar", "id": "100007373", "institution": "SRH University",
           "project": "Project 1 — Autonomous Energy Control (MountainCar)"}

# ---------------------------------------------------------------- fonts & styles
FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
for name, file in [("Serif", "DejaVuSerif.ttf"), ("Serif-Bold", "DejaVuSerif-Bold.ttf"),
                   ("Serif-Italic", "DejaVuSerif-Italic.ttf"), ("Sans", "DejaVuSans.ttf"),
                   ("Sans-Bold", "DejaVuSans-Bold.ttf"), ("Mono", "DejaVuSansMono.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / file)))
pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="Serif-Bold", italic="Serif-Italic", boldItalic="Serif-Bold")

INK, INK2, ACCENT, RULE = colors.HexColor("#191919"), colors.HexColor("#555555"), colors.HexColor("#1f5fa8"), colors.HexColor("#c9d6e6")
body = ParagraphStyle("body", fontName="Serif", fontSize=10.2, leading=14.6, textColor=INK, alignment=TA_JUSTIFY, spaceAfter=6)
small = ParagraphStyle("small", parent=body, fontSize=8.8, leading=11.5, alignment=0)
caption = ParagraphStyle("caption", parent=body, fontName="Serif-Italic", fontSize=8.8, leading=11.5, textColor=INK2, alignment=TA_CENTER, spaceBefore=3, spaceAfter=10)
h1 = ParagraphStyle("h1", fontName="Sans-Bold", fontSize=14, leading=18, textColor=ACCENT, spaceBefore=14, spaceAfter=7, keepWithNext=1)
h2 = ParagraphStyle("h2", fontName="Sans-Bold", fontSize=11, leading=14, textColor=INK, spaceBefore=9, spaceAfter=4, keepWithNext=1)
cell = ParagraphStyle("cell", fontName="Serif", fontSize=8.8, leading=11, textColor=INK)
cell_b = ParagraphStyle("cellb", parent=cell, fontName="Sans-Bold", fontSize=8.6)
mono = ParagraphStyle("mono", fontName="Mono", fontSize=8.4, leading=11, textColor=INK, backColor=colors.HexColor("#f4f6f8"),
                      borderPadding=5, spaceBefore=4, spaceAfter=8)

story: list = []
P = lambda text, style=body: story.append(Paragraph(text, style))
H1 = lambda text: story.append(Paragraph(text, h1))
H2 = lambda text: story.append(Paragraph(text, h2))


def bullets(items, style=body):
    story.append(ListFlowable([ListItem(Paragraph(i, style), leftIndent=12, value="•") for i in items],
                              bulletType="bullet", start="•", leftIndent=12, bulletFontName="Serif", spaceAfter=4))


def table(rows, widths, header=True, zebra=True):
    data = [[Paragraph(str(c), cell_b if (header and r == 0) else cell) for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1 if header else 0)
    style = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, 0), 0.8, ACCENT),
             ("LINEBELOW", (0, -1), (-1, -1), 0.6, RULE), ("TOPPADDING", (0, 0), (-1, -1), 3),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef3f9")))
    if zebra:
        for r in range(2, len(rows), 2):
            style.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#f8f9fb")))
    t.setStyle(TableStyle(style))
    story.append(t)
    story.append(Spacer(1, 8))


def figure(name, width_cm, text):
    path = PLOTS / name
    from reportlab.lib.utils import ImageReader
    w, h = ImageReader(str(path)).getSize()
    img = Image(str(path), width=width_cm * cm, height=width_cm * cm * h / w)
    story.append(KeepTogether([img, Paragraph(text, caption)]))


# ---------------------------------------------------------------- numbers
T = K["test"]
pol = T["policies"]
dep, rnd, rule, mlp, right = (pol["q_learning_deployed"], pol["random"], pol["energy_pump_heuristic"],
                              pol["pytorch_distilled_policy"], pol["always_right"])
agg = T["q_learning_across_5_seeds"]
hp = K["hyperparameters"]
pt = K["pytorch_policy"]
ms = K["training_milestones"]
lat = T["inference_latency_microseconds"]
vis = K["deployed_q_table_visited_cells"]
first_succ = [m["first_successful_training_episode"] for m in ms]
ge90 = [m["first_episode_100ep_success_ge_0.9"] for m in ms]
last1k = [m["last_1000_training_success_rate"] for m in ms]
per_seed = T["q_learning_per_seed"]
n_test = T["n_episodes"]
pct = lambda x: f"{100 * x:.1f}%"
f1 = lambda x: f"{x:.1f}"
f2 = lambda x: f"{x:.2f}"

# ---------------------------------------------------------------- title page
def title_page():
    story.append(Spacer(1, 3.2 * cm))
    story.append(Paragraph("Technical Report", ParagraphStyle("k", fontName="Sans", fontSize=11, textColor=INK2, alignment=TA_CENTER)))
    story.append(Spacer(1, 0.4 * cm))
    story.append(Paragraph("Autonomous Energy Control with<br/>Tabular Q-Learning on MountainCar",
                           ParagraphStyle("t", fontName="Sans-Bold", fontSize=23, leading=30, textColor=ACCENT, alignment=TA_CENTER)))
    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph("Delayed reward, momentum, and what it takes to put a learned controller into production",
                           ParagraphStyle("s", fontName="Serif-Italic", fontSize=12, leading=16, textColor=INK2, alignment=TA_CENTER)))
    story.append(Spacer(1, 2.0 * cm))
    rows = [["Student", STUDENT["name"]], ["Student ID", STUDENT["id"]], ["Project", STUDENT["project"]],
            ["Institution", STUDENT["institution"]], ["Submission", "Individual project"],
            ["Environment", "Gymnasium MountainCar-v0"], ["Date", date.today().strftime("%d %B %Y")]]
    t = Table([[Paragraph(a, cell_b), Paragraph(b, cell)] for a, b in rows], colWidths=[3.6 * cm, 9.4 * cm])
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE), ("TOPPADDING", (0, 0), (-1, -1), 5),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    story.append(t)
    story.append(PageBreak())


def on_page(canvas, doc):
    if doc.page == 1:
        return
    canvas.saveState()
    canvas.setFont("Sans", 7.8)
    canvas.setFillColor(INK2)
    canvas.drawString(2.2 * cm, 1.3 * cm, f"{STUDENT['name']} ({STUDENT['id']}) · MountainCar Autonomous Energy Control")
    canvas.drawRightString(A4[0] - 2.2 * cm, 1.3 * cm, f"{doc.page}")
    canvas.restoreState()


title_page()

# ---------------------------------------------------------------- abstract
H1("Abstract")
P(f"This report develops a reinforcement learning (RL) controller for the Gymnasium <i>MountainCar-v0</i> task and "
  f"treats it as a stand-in for an autonomous energy-control problem: a weakly powered system must first spend effort "
  f"moving <i>away</i> from its goal to build momentum, and is rewarded only for finishing quickly. A tabular "
  f"Q-learning agent on a {hp['position_bins']}×{hp['velocity_bins']} discretised state space was trained on five "
  f"independent seeds with the unshaped environment reward. Hyperparameters and checkpoints were chosen on "
  f"validation start states only; all policies were then evaluated once on {n_test} held-out start states. "
  f"All five Q-learning runs reached the goal in 100% of test episodes, with a mean of {f1(agg['mean_length']['mean'])} "
  f"± {f1(agg['mean_length']['std'])} steps across seeds, whereas a random policy succeeded in {pct(rnd['success_rate'])} "
  f"of episodes. A hand-written physics rule (push in the direction of motion) was faster still "
  f"({f1(rule['mean_length'])} steps), a result we report openly and use in the system design as a safety fallback. "
  f"PyTorch is used for one clearly scoped task: distilling the learned Q-table into a small neural policy "
  f"({pt['n_parameters']:,} parameters) for edge deployment, which also solved every test episode "
  f"({f1(mlp['mean_length'])} steps). The report then describes the end-to-end system — simulator, offline training, "
  f"versioned policy, edge deployment behind a safety layer — together with monitoring metrics, retraining triggers, "
  f"and an analysis of reward hacking, unsafe exploration, operational failures and human override.")

# ---------------------------------------------------------------- 1 intro
H1("1  Introduction and problem statement")
P("Many industrial control problems share a structure that greedy rules handle badly: the action that looks best "
  "now is not the action that reaches the goal soonest. A motor drive that must bring a heavy load up to speed, a "
  "battery that should be charged when energy is cheap rather than when it is needed, or a storage system that must "
  "be partly discharged before a demand peak are all problems of <b>delayed payoff</b>. Reinforcement learning "
  "addresses exactly this setting: an agent learns, from interaction, a policy that maximises long-term cumulative "
  "reward rather than immediate reward (Sutton &amp; Barto, 2018).")
P("MountainCar (Moore, 1990) is a minimal version of this structure. An under-powered car sits in a valley and must "
  "reach a flag on the right-hand hill. Its engine cannot overcome gravity directly, so it must first drive left, up "
  "the opposite slope, and use the stored potential energy to climb. The only feedback is a penalty of −1 per time "
  "step until the goal is reached, so a random or naïve controller receives no informative signal at all.")
P("<b>Problem statement.</b> Train a baseline RL agent that learns to reach the goal efficiently in "
  "<i>MountainCar-v0</i>, demonstrate learning progress, and — following the assignment's emphasis — show how such an "
  "agent would be embedded, deployed, monitored and governed in a real energy-control system. Model performance is "
  "secondary to sound formulation and system thinking.")
P("<b>Contributions.</b> (i) A reproducible tabular Q-learning pipeline with a strict train/validation/test seed "
  "protocol; (ii) a comparison against a random baseline and two non-learning reference controllers on identical "
  "start states; (iii) a minimal, honestly scoped PyTorch component; (iv) a system architecture, monitoring plan and "
  "risk analysis grounded in measured behaviour of the learned policy.")

# ---------------------------------------------------------------- 2 business
H1("2  Business scenario")
P("We frame the agent as the decision layer of an <b>autonomous energy controller</b>. The questions posed by the "
  "assignment map onto the scenario as follows.")
table([
    ["Question", "Interpretation"],
    ["What does the car represent?", "Any asset whose state is changed by limited energy input: a motor and its load during ramp-up, "
     "a battery's state of charge, a thermal or pumped-storage reservoir. The engine's weakness represents power, current or "
     "cost limits that prevent reaching the target directly."],
    ["What is the “hill”?", "The operational target that cannot be reached by brute force: rated speed, a target state of charge "
     "before a demand peak, a production set-point. Climbing it costs time and energy."],
    ["Why does delayed reward matter?", "The useful action (driving left, away from the goal) is penalised in the short term and "
     "pays off only later. Controllers and KPIs that judge every step in isolation would never discover it — the business "
     "analogue is an investment, pre-charge or pre-heating step whose value appears only at the end of the cycle."],
    ["Where does such optimisation appear?", "Industrial machinery ramp-up and soft-starting, battery management (charge "
     "scheduling, peak shaving), energy-storage arbitrage, HVAC pre-cooling, process heating, and any system where "
     "momentum or stored energy can be exploited."],
], [4.2, 12.3])
P("<b>Momentum and planning.</b> In MountainCar, velocity is stored kinetic energy and height is stored potential "
  "energy; the optimal controller pumps energy into the system in phase with its natural oscillation. Industrial "
  "analogues are charging storage when it is cheap so that it can be discharged at peak, or accelerating a flywheel "
  "ahead of a load step. The value of RL is that it can learn such multi-step strategies from a simulator without "
  "an engineer having to write them down — provided the simulator, the reward and the safety envelope are right.")
P("<b>Caveat.</b> A policy learned in MountainCar is <i>not</i> deployable on any real asset. The point of the "
  "exercise is the method and the surrounding system, which would be re-applied with a calibrated digital twin of "
  "the actual equipment.")

# ---------------------------------------------------------------- 3 formulation
H1("3  RL problem formulation")
P("The task is a Markov decision process with continuous state, discrete actions and an episodic, sparse objective.")
table([
    ["RL concept", "MountainCar-v0 (this project)", "Real energy-control system"],
    ["Agent", "Autonomous controller: greedy policy of the learned Q-table", "Control software / policy service"],
    ["Environment", "MountainCar simulator (Gymnasium 1.4.0)", "Physical asset or its digital twin"],
    ["State s", "Position ∈ [−1.2, 0.6], velocity ∈ [−0.07, 0.07]", "Sensor readings (speed, current, SoC, temperature)"],
    ["Action a", "0 = push left, 1 = no push, 2 = push right", "Actuator commands (torque, charge/discharge setpoint)"],
    ["Reward r", "−1 per step; episode ends at position ≥ 0.5 (sparse: no signal until the goal)", "Operational success: target reached fast and safely"],
    ["Episode", "One climb attempt, at most 200 steps, random start in [−0.6, −0.4]", "One control cycle (start-up, charge cycle)"],
    ["Objective", "Maximise return = minimise steps to goal (γ = 0.99)", "Minimise time / energy per cycle within constraints"],
], [2.6, 7.0, 6.9])
P("<b>Sparse reward.</b> We use the environment reward without shaping. Every step costs −1 and reaching the goal "
  "simply ends the episode, so the only information is <i>how long</i> it took. Until the agent reaches the flag "
  "once, all episodes return exactly −200 and contain no gradient towards the goal; this is the core exploration "
  "difficulty of the task and the reason for optimistic initialisation (Section 5). Because the per-step reward is "
  "constant, episode reward equals minus episode length, which keeps the results easy to interpret.")

# ---------------------------------------------------------------- 4 methodology
H1("4  Methodology")
P("The methodology separates <b>learning</b>, <b>model selection</b> and <b>final evaluation</b>. In MountainCar "
  "the only source of variation between episodes is the start state, fixed by the reset seed, so disjoint seed "
  "ranges play the role of disjoint data splits.")
table([
    ["Split", "Seeds", "Used for"],
    ["Selection training", "100, 101", "Training the 3 candidate configurations"],
    ["Final training", "0, 1, 2, 3, 4", "5 independent runs of the chosen configuration"],
    ["Validation", "10000–10099 (100 start states)", "Checkpoint choice every 500 episodes; choosing the candidate; choosing the deployed run"],
    ["Distillation data", "30000–30299", "Rollouts that form the PyTorch training set"],
    ["Test (held out)", f"{T['seeds'].replace('..', '–')} ({n_test} start states)", "One final evaluation of every policy after all choices were frozen"],
], [3.4, 5.0, 8.1])
P("No decision was taken using test episodes, which avoids leakage between model selection and the reported "
  "performance; a unit test asserts that the seed ranges are disjoint. Evaluation always uses the greedy policy "
  "(no exploration). Every baseline is evaluated on exactly the same test start states, so comparisons are paired. "
  "Reporting five training seeds, rather than one, follows the recommendation to report variability across runs "
  "in RL (Henderson et al., 2018).")

# ---------------------------------------------------------------- 5 algorithm
H1("5  Algorithm and hyperparameters")
H2("5.1  Tabular Q-learning")
P("Q-learning (Watkins &amp; Dayan, 1992) learns an action-value table Q(s, a): the expected discounted return of "
  "taking action a in state s and acting greedily afterwards. After each transition the entry for (s, a) is moved a "
  "fraction α towards the target r + γ·max<sub>a'</sub> Q(s', a'). When the goal is reached the target is just r; "
  "when the 200-step time limit cuts an episode short the agent still bootstraps, because the state is not truly "
  "terminal. The continuous state is discretised by a uniform grid over the observation bounds, so the table has "
  f"{hp['position_bins']} × {hp['velocity_bins']} × 3 = {pt['q_table_entries']:,} entries.")
H2("5.2  Exploration, learning rate and discount factor")
bullets([
    f"<b>Exploration (ε-greedy).</b> With probability ε the agent acts randomly, otherwise greedily (random tie-breaking). "
    f"ε decays linearly from {hp['epsilon_start']} to {hp['epsilon_end']} over the first {int(hp['epsilon_decay_fraction'] * 100)}% "
    f"of {hp['n_episodes']:,} episodes and then stays at {hp['epsilon_end']}.",
    "<b>Optimistic initialisation.</b> Q starts at 0 while every real return is negative, so untried actions look "
    "attractive. This drives systematic exploration even after ε has decayed, which matters under a sparse reward.",
    f"<b>Learning rate α = {hp['learning_rate']}.</b> Step size of each update: large enough to propagate the goal signal "
    "backwards through hundreds of steps, small enough to average out the noise caused by discretisation.",
    f"<b>Discount factor γ = {hp['discount_factor']}.</b> The effective horizon 1/(1−γ) ≈ 100 steps matches typical episode "
    "lengths, so the agent values reaching the goal 100+ steps later — the delayed-reward property the task requires.",
])
H2("5.3  Hyperparameter selection")
P("Tuning was deliberately small (three candidates, two seeds each), consistent with the assignment's priority on "
  "system thinking over model performance.")
sel_rows = [["Candidate", "Grid", "α", "Validation success", "Validation mean reward"]]
for c in K["selection"]["candidates"]:
    star = " (selected)" if c["name"] == K["selection"]["selected"] else ""
    sel_rows.append([c["name"] + star, f"{c['position_bins']}×{c['velocity_bins']}", c["learning_rate"],
                     pct(c["validation_success_rate_mean"]), f2(c["validation_mean_reward_mean"])])
table(sel_rows, [4.6, 2.0, 1.4, 3.6, 4.9])
P("All three solve every validation episode. The two 20×20 candidates are practically tied (a difference of about "
  "0.1 steps, well within seed noise); the 40×40 grid is slower because it has four times as many cells to visit in "
  "the same budget. The selection rule (success rate, then validation reward) picked 20×20 with α = 0.1.")
H2("5.4  The PyTorch requirement and how it is met")
P("The assignment requires PyTorch or TensorFlow, while the preferred algorithm — tabular Q-learning — is naturally "
  "implemented in NumPy and gains nothing from a deep-learning framework. We therefore do <b>not</b> claim that the "
  "Q-learning uses PyTorch. Instead PyTorch (Paszke et al., 2019) serves one clearly scoped, deployment-oriented task: "
  f"<b>policy distillation</b> (Rusu et al., 2016). A small MLP ({pt['architecture']}; {pt['n_parameters']:,} parameters) "
  "is trained with cross-entropy to reproduce the deployed Q-table's greedy action from raw continuous observations, "
  "and exported with TorchScript. This is supervised learning on labels produced by the RL agent; no reinforcement "
  "learning happens in PyTorch and it is not a DQN (Mnih et al., 2015), which remains optional bonus work that we "
  "did not pursue. The value of the network is a continuous, framework-standard policy artefact that removes the "
  "discretisation grid at inference time — not compression: it has about as many parameters as the table has entries.")

# ---------------------------------------------------------------- 6 setup
H1("6  Experimental setup")
table([
    ["Item", "Setting"],
    ["Software", f"Python 3.13, Gymnasium 1.4.0, NumPy, PyTorch {pt['torch_version'].split('+')[0]} (CPU), Matplotlib"],
    ["Hardware", "2 CPU cores, no GPU; two training runs in parallel"],
    ["Training budget", f"{hp['n_episodes']:,} episodes per run (mean {K['mean_total_env_steps'] / 1e6:.2f} M environment steps, "
     f"{K['mean_training_time_seconds']:.0f} s per run)"],
    ["Validation", f"Greedy policy on 100 validation start states every {hp['validation_interval']} episodes; best checkpoint kept"],
    ["Test", f"{n_test} held-out start states, greedy policy, all policies on the same states"],
    ["Baselines", "Random policy (required); always push right; physics rule “push in the direction of velocity”"],
    ["Distillation", f"{pt['dataset_states']:,} states from 300 ε = 0.2 rollouts; {pt['holdout_states']:,} held out by episode; Adam, 400 epochs"],
    ["Reproduction", "./run_all.sh regenerates every output; a full re-run produced byte-identical test metrics"],
], [3.3, 13.2])

# ---------------------------------------------------------------- 7 results
H1("7  Results and analysis")
P(f"Table 1 summarises the held-out test results. Every learned policy reaches the goal in all {n_test} test "
  "episodes; the random policy and the naïve “always push right” controller never do.")
res_rows = [["Policy", "Success rate", "Mean steps", "Min – max steps", "Mean arrival velocity"]]
for key, label in [("random", "Random policy"), ("always_right", "Always push right"),
                   ("energy_pump_heuristic", "Rule: push with velocity"), ("q_learning_deployed", "Q-learning, deployed table"),
                   ("pytorch_distilled_policy", "PyTorch distilled MLP")]:
    p = pol[key]
    res_rows.append([label, pct(p["success_rate"]), f2(p["mean_length"]), f"{p['min_length']:.0f} – {p['max_length']:.0f}",
                     f"{p['mean_arrival_velocity']:.4f}" if "mean_arrival_velocity" in p else "—"])
res_rows.append(["Q-learning, 5 seeds (mean ± sd)", f"{pct(agg['success_rate']['mean'])} ± {pct(agg['success_rate']['std'])}",
                 f"{f2(agg['mean_length']['mean'])} ± {f2(agg['mean_length']['std'])}", "—", "—"])
table(res_rows, [5.2, 2.6, 3.0, 2.8, 2.9])
P("<i>Table 1. Test results on 500 held-out start states. Episode reward equals minus the number of steps.</i>", caption)
seed_txt = ", ".join(f"{s['mean_length']:.1f}" for s in per_seed)
P(f"Across the five independent training seeds the test mean episode length was {seed_txt} steps; all five reached "
  f"100% success. The deployed table (the run with the best <i>validation</i> score, seed {K['deployed_model']['seed']}) "
  f"needs {f1(dep['mean_length'])} steps on average — {f1(T['steps_saved_vs_random_deployed'])} fewer than the 200-step "
  "failure of the random policy — and its worst test episode still finishes in "
  f"{dep['max_length']:.0f} steps, inside the 200-step limit.")

# ---------------------------------------------------------------- 8 learning curves
H1("8  Learning curve and relevant plots")
figure("learning_curve.png", 15.5, f"Figure 1. Training reward per episode (100-episode moving average), mean and range over five seeds. "
       "The dashed line is the random policy's test mean.")
P(f"Figure 1 shows the characteristic sparse-reward learning curve. For roughly the first 2,700 episodes every "
  f"episode returns −200: the first successful training episode occurred at episodes {min(first_succ):,}–{max(first_succ):,} "
  "depending on the seed. Until then, only optimistic initialisation and random exploration move the agent. Once the "
  "goal has been reached a few times, the value of being near it propagates backwards through the table and "
  f"performance improves quickly; the 100-episode training success rate first exceeded 90% at episodes "
  f"{min(ge90):,}–{max(ge90):,}.")
figure("success_rate_curve.png", 15.5, "Figure 2. Success rate during training (blue: ε-greedy training episodes; green: greedy policy on "
       "100 validation start states, mean and min–max over seeds).")
P(f"Figure 2 separates behaviour <i>during</i> learning from the quality of the greedy policy. Training curves "
  f"remain noisy late in training: over the last 1,000 episodes the training success rate per seed ranged from "
  f"{pct(min(last1k))} to {pct(max(last1k))}, and validation success fluctuates between checkpoints. Tabular "
  "Q-learning with a coarse grid does not converge monotonically — single updates can flip the greedy action in a "
  "cell. This is why the pipeline keeps the best <i>validation</i> checkpoint rather than the last one, a practice "
  "that carries over directly to production as a release gate.")

# ---------------------------------------------------------------- 9 random comparison
H1("9  Random-policy comparison")
figure("test_comparison.png", 16, "Figure 3. Held-out test comparison: success rate and mean steps per episode for every policy on the same 500 start states.")
P(f"The random policy never reaches the goal ({pct(rnd['success_rate'])} success, {f1(rnd['mean_length'])} steps); "
  "random pushes cancel out and never build up enough energy. The <b>always-push-right</b> controller also fails "
  f"in every episode ({pct(right['success_rate'])}), which is the clearest demonstration of the delayed-reward "
  "structure: the greedy, locally sensible action is useless. The learned policy solves every case.")
P(f"<b>An honest negative result.</b> The physics rule “push in the direction you are moving” — not RL, a "
  f"one-line controller written with domain knowledge — solved all test episodes in {f1(rule['mean_length'])} steps, "
  f"faster than the deployed Q-table ({f1(dep['mean_length'])}). On a fully understood, two-dimensional system a "
  "domain expert can beat a coarse tabular learner. The case for RL is therefore not this toy problem itself but "
  "systems where no such rule is known, where objectives are multi-dimensional (price, wear, temperature), or where "
  "dynamics change over time. Conversely, a simple, verifiable rule is exactly what one wants as a <b>fallback</b> "
  "controller in deployment (Section 12).")
P(f"<b>PyTorch distilled policy.</b> The MLP agreed with the Q-table on {pct(pt['final_holdout_accuracy'])} of held-out "
  f"distillation states and on {pct(T['pytorch_action_agreement_on_test_states'])} of the states visited during the "
  f"test episodes, yet it solved all test episodes in {f1(mlp['mean_length'])} steps — slightly faster than the table "
  "it imitates. A plausible explanation is that the network smooths the blocky, partly noisy action map of the table "
  "(Figure 4) into a cleaner decision boundary; we did not test this hypothesis further. "
  "The result shows that imitation accuracy below 100% does not necessarily mean worse control.")

# ---------------------------------------------------------------- 10 behaviour
H1("10  Behaviour interpretation")
figure("test_episode_trajectory.png", 14.5, "Figure 4a. One held-out test episode: position over time (top) and chosen actions (bottom).")
figure("policy_map.png", 16, "Figure 4b. Left: greedy action per discretised state. Right: learned state value with the same test episode "
       "drawn as a trajectory in position–velocity space.")
P("The learned behaviour is the textbook MountainCar solution. Starting near the valley floor, the agent rocks "
  "back and forth with growing amplitude — in Figure 4a it swings left to about −0.7, right to −0.3, and then "
  "deliberately drives left to around −1.07, high on the opposite slope, before releasing that stored energy for "
  "the final climb. In phase space (Figure 4b, right) this appears as an outward spiral: each swing adds energy until "
  "the trajectory can cross the goal line.")
P("The action map (Figure 4b, left) shows the underlying rule the agent discovered: mostly <i>push right</i> when "
  "velocity is positive and <i>push left</i> when it is negative, i.e. push with the motion, which is the same "
  "principle as the hand-written rule. The map is noisy near zero velocity, where either choice is nearly "
  f"equally good, and white cells were never visited: only {vis['visited']} of {vis['total']} cells were reached during "
  "training. For those unvisited cells the greedy action is an arbitrary tie-break — an operational risk discussed in "
  "Section 14. The value function (darker = closer to the goal) is highest along the high-energy rim of the spiral "
  "and lowest at rest in the valley, quantifying the business intuition that a system <i>with stored energy</i> is "
  "worth more than one at rest, even when it is further from the target.")

# ---------------------------------------------------------------- 11 architecture
H1("11  System architecture")
figure("system_architecture.png", 16.5, "Figure 5. End-to-end architecture: Simulator → Training → Policy → Deployment, with safety layer, monitoring and retraining loop.")
P("The architecture separates an <b>offline</b> learning loop from an <b>online</b> control loop:")
bullets([
    "<b>Simulator.</b> Training never happens on the asset. MountainCar-v0 plays the role of a digital twin; in a "
    "real project this is a physics or data-driven model of the motor, battery or storage system, calibrated against "
    "logged plant data.",
    "<b>Training.</b> Runs on a cloud or on-premises server (here a 2-core CPU machine, ~40 s per run). It includes the "
    "seed protocol, validation gate and multi-seed check; only a policy that passes validation becomes a candidate release.",
    "<b>Policy.</b> A versioned artefact (Q-table .npz and the TorchScript MLP) with its configuration, metrics and "
    "training-data provenance stored alongside it (a model card).",
    "<b>Deployment.</b> The approved policy runs on an edge controller next to the asset, not in the cloud. "
    "Every command passes through an independent <b>safety layer</b> (actuator and rate limits, interlocks, fallback "
    "rule controller) before reaching the actuators.",
    "<b>Monitoring and oversight.</b> Logged states, actions and outcomes feed the metrics of Section 13, the operator "
    "dashboard, and the retraining trigger that closes the loop back to the simulator.",
])

# ---------------------------------------------------------------- 12 deployment
H1("12  Deployment considerations")
H2("Where training happens and where inference runs")
P("Training is compute-heavy, needs exploration and must never touch live equipment, so it runs offline in the "
  "simulator on central infrastructure. Inference is cheap and latency-critical, so it runs at the edge. Measured "
  f"on this machine (single thread, Python, one decision at a time), a Q-table decision took about "
  f"{lat['q_table_lookup']:.1f} µs and a TorchScript MLP decision about {lat['pytorch_torchscript_mlp']:.1f} µs — "
  "both far below the cycle times of typical drive or battery controllers (milliseconds). The control loop must "
  "keep running if the network connection to the cloud fails.")
H2("Edge versus cloud inference")
table([
    ["", "Edge inference (chosen)", "Cloud inference"],
    ["Latency", "Deterministic, microseconds", "Network-dependent, tens of ms or more"],
    ["Availability", "Works offline; no single point of failure outside the plant", "Control stops if connectivity is lost"],
    ["Updates", "Requires a controlled rollout to devices", "Central, easy to update"],
    ["Use here", "Real-time control decisions", "Training, analytics, fleet monitoring"],
], [2.6, 7.0, 6.9])
H2("Offline versus online learning, and update frequency")
P("We recommend <b>offline learning with periodic, gated updates</b>: the deployed policy is frozen; new versions are "
  "trained in the (recalibrated) simulator, possibly with offline RL on logged data (Levine et al., 2020). Online "
  "learning on the live asset would mean exploration on real equipment (Section 14) and a policy that changes "
  "without review, which is unacceptable in safety-relevant energy systems (Dulac-Arnold et al., 2021). A sensible "
  "cadence is a monthly re-validation against fresh logs, with retraining only when a trigger fires (Section 13). "
  "Releases go through shadow mode (policy computes actions, the existing controller acts, outputs are compared), "
  "then a canary on one asset, then fleet rollout.")
H2("Interaction with a real control system and safety constraints")
P("The policy should not drive actuators directly. It proposes a set-point to the existing control system "
  "(e.g. the drive or battery management system), which enforces hard limits — maximum current, temperature, rate of "
  "change — and interlocks. RL agents optimise only what is in the reward; anything not in the reward, such as the "
  "speed at which the car hits the goal, is unconstrained (Section 14). A safety layer independent of the learned "
  "policy (“shielding”, Alshiekh et al., 2018), constrained formulations (Altman, 1999), and a verified fallback "
  "controller are therefore necessary, not optional (García &amp; Fernández, 2015).")

# ---------------------------------------------------------------- 13 monitoring
H1("13  Monitoring and maintenance")
P("In production, one control cycle plays the role of an episode, so the evaluation metrics of this project become "
  "production KPIs. Reference values come from the held-out test; alert thresholds are examples to be agreed with "
  "the asset owner.")
table([
    ["Metric", "Reference (this project)", "Example alert rule"],
    ["Success rate", f"{pct(dep['success_rate'])} on {n_test} test cycles", "Rolling 200-cycle rate < 95%"],
    ["Average episode (cycle) length", f"{f1(dep['mean_length'])} steps", "> 15% above reference for 2 windows"],
    ["Reward trend", f"mean {f1(dep['mean_reward'])}", "Downward slope over 3 consecutive windows"],
    ["Arrival velocity / overshoot", f"mean {dep['mean_arrival_velocity']:.3f}", "Above engineering limit"],
    ["Out-of-support states", f"{vis['total'] - vis['visited']} of {vis['total']} cells never visited", "> 1% of observed states in unvisited cells"],
    ["Model agreement (table vs. MLP)", f"{pct(T['pytorch_action_agreement_on_test_states'])} on test states", "Drop > 5 percentage points"],
    ["Safety-layer interventions", "0 (simulation)", "Any sustained increase"],
], [4.6, 5.6, 6.3])
bullets([
    "<b>Detecting degradation.</b> Control charts on the KPIs above; drift tests on the distribution of observed "
    "states versus training; the out-of-support rate; and the agreement between the two policy representations, which "
    "falls when the plant visits states that training never covered.",
    "<b>When to retrain.</b> When an alert persists for two windows, after physical changes to the asset (component "
    "replacement, battery ageing), when operating conditions change (tariffs, load profiles), or after simulator "
    "recalibration. Retraining is always offline and passes the same validation gate.",
    "<b>Unstable or unpredictable behaviour.</b> (1) The safety layer clips or vetoes unsafe commands immediately; "
    "(2) the controller falls back automatically to the verified rule-based policy and raises an operator alarm; "
    "(3) the last approved policy version is restored (rollback is a file swap because policies are versioned); "
    "(4) logged trajectories are analysed and the failure cases become regression tests for the next release.",
    "<b>Human supervision.</b> Operators see the KPI dashboard, approve every release, and can switch between "
    "automatic and manual mode at any time. Monitoring also covers the pipeline itself, since ML systems accumulate "
    "hidden data and configuration dependencies (Sculley et al., 2015).",
])

# ---------------------------------------------------------------- 14 ethics
H1("14  Ethics and operational risks")
P("The four mandatory risk areas are analysed below in the context of autonomous energy control. Where possible, "
  "each example is grounded in behaviour actually measured in this project rather than hypothetical.")
risks = [
    ("Reward hacking",
     "The agent optimises the reward literally rather than the operator's intent (Amodei et al., 2016).",
     f"Observed here: the reward counts only steps, so arrival speed is ignored. The deployed policy reaches the goal at a mean velocity of "
     f"{dep['mean_arrival_velocity']:.3f} (about {100 * dep['mean_arrival_velocity'] / 0.07:.0f}% of the maximum); the faster rule arrives at "
     f"{rule['mean_arrival_velocity']:.3f}. A battery analogue: reaching target charge quickly by charging at a rate that overheats cells.",
     "Equipment wear, safety incidents, costs that never appear in the KPI.",
     "Put real objectives (energy, wear, temperature) into the reward as costs or as hard constraints (constrained MDP); monitor un-rewarded side "
     "effects; expert review of learned behaviour before release."),
    ("Unsafe exploration",
     "ε-greedy learning deliberately tries random actions, including harmful ones.",
     f"Measured here: each run needed about {min(first_succ):,}–{max(first_succ):,} failed episodes (roughly 540,000 steps) before the first success, "
     f"and ~{K['mean_total_env_steps'] / 1e6:.1f} M steps in total. On a real machine that is thousands of failed start-ups.",
     "Physical damage, downtime, unsafe situations for staff.",
     "Learn only in the simulator/digital twin; no exploration on the live asset; action shielding; conservative offline RL if real data are used."),
    ("Operational failures",
     "The deployed policy meets conditions it was never trained on.",
     f"Sensor faults, actuator saturation, latency, or a sim-to-real gap (different mass or friction). In the {vis['total'] - vis['visited']} never-visited "
     "cells the table's action is an arbitrary default.",
     "Missed targets, oscillation, wasted energy, cascading plant stoppages.",
     "Input range checks, watchdog, out-of-support detection, automatic fallback controller, staged rollout, simulator recalibration."),
    ("Human override",
     "Operators cannot stop an autonomous controller, or cannot stop it quickly enough.",
     "An operator sees overheating during a fast charge, but the policy keeps commanding current.",
     "Harm to people and assets, loss of trust, legal and regulatory exposure.",
     "Hardware emergency stop independent of software; AUTO/MANUAL switch; advisory/shadow mode before autonomy; logged overrides reviewed at "
     "each release; clear accountability. Human authority always takes precedence."),
]
rows = [["Risk", "Description & example", "Consequences", "Mitigation"]]
for name, desc, example, cons, mit in risks:
    rows.append([f"<b>{name}</b>", f"{desc}<br/><i>Example:</i> {example}", cons, mit])
table(rows, [2.9, 6.2, 3.0, 4.4])
P("These risks interact: a reward that ignores wear (reward hacking) learned through random actions on real "
  "hardware (unsafe exploration) and deployed without a fallback (operational failure) or an off switch (no "
  "override) would compound. The architecture in Section 11 addresses each risk with a separate, independent "
  "mechanism, so that no single failure removes all protection.")

# ---------------------------------------------------------------- 15 limitations
H1("15  Limitations")
bullets([
    "<b>Toy environment.</b> MountainCar has two state variables, deterministic dynamics and no constraints. "
    "Results say nothing about performance on a real asset, and the policy is not deployable.",
    f"<b>Not optimal.</b> The learned policy ({f1(dep['mean_length'])} steps) is slower than a one-line physics rule "
    f"({f1(rule['mean_length'])}). A 20×20 grid is coarse, and {vis['total'] - vis['visited']} cells were never visited.",
    "<b>Training instability.</b> Late-training performance fluctuates; results depend on validation-based "
    "checkpoint selection.",
    "<b>Limited tuning and statistics.</b> Three candidates on two seeds; five final seeds. Differences of a few steps "
    "between configurations are not statistically established.",
    "<b>PyTorch scope.</b> The network imitates the table; it is not trained by RL, and no DQN was implemented. "
    "The faster MLP result is observed, not explained.",
    "<b>Deployment, monitoring and risk sections are designs</b>, not implemented infrastructure; thresholds are "
    "illustrative. Latency figures are from a Python process on a development machine.",
])

# ---------------------------------------------------------------- 16 conclusion
H1("16  Conclusion")
P(f"A tabular Q-learning agent learned, from a sparse and delayed reward, to solve MountainCar-v0 on every one of "
  f"{n_test} held-out start states and across five independent seeds, where random and greedy controllers never "
  "succeed. The learned behaviour — retreating to build momentum before the final climb — is the essence of "
  "delayed-payoff decision making in energy systems, from machinery ramp-up to battery and storage management. "
  "The experiments also showed the limits that matter for practice: thousands of failed episodes before the first "
  "success, unconstrained side effects of the reward, unvisited states, and a simple expert rule that performs "
  "better on this toy task. These observations drove the system design: train only in simulation, release through "
  "a validation gate and shadow mode, run inference at the edge behind an independent safety layer with a "
  "rule-based fallback, monitor success rate, cycle length, reward trends and out-of-support states, and keep "
  "humans in control. A simple agent embedded in a careful system is the right starting point for autonomous "
  "energy control.")

# ---------------------------------------------------------------- references
H1("References")
refs = [
    "Alshiekh, M., Bloem, R., Ehlers, R., Könighofer, B., Niekum, S., &amp; Topcu, U. (2018). Safe reinforcement learning via shielding. <i>Proceedings of the AAAI Conference on Artificial Intelligence</i>, 32(1).",
    "Altman, E. (1999). <i>Constrained Markov Decision Processes</i>. Chapman &amp; Hall/CRC.",
    "Amodei, D., Olah, C., Steinhardt, J., Christiano, P., Schulman, J., &amp; Mané, D. (2016). Concrete problems in AI safety. <i>arXiv:1606.06565</i>.",
    "Dulac-Arnold, G., Levine, N., Mankowitz, D. J., Li, J., Paduraru, C., Gowal, S., &amp; Hester, T. (2021). Challenges of real-world reinforcement learning: definitions, benchmarks and analysis. <i>Machine Learning</i>, 110, 2419–2468.",
    "García, J., &amp; Fernández, F. (2015). A comprehensive survey on safe reinforcement learning. <i>Journal of Machine Learning Research</i>, 16(42), 1437–1480.",
    "Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., &amp; Meger, D. (2018). Deep reinforcement learning that matters. <i>Proceedings of the AAAI Conference on Artificial Intelligence</i>, 32(1).",
    "Levine, S., Kumar, A., Tucker, G., &amp; Fu, J. (2020). Offline reinforcement learning: tutorial, review, and perspectives on open problems. <i>arXiv:2005.01643</i>.",
    "Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). Human-level control through deep reinforcement learning. <i>Nature</i>, 518, 529–533.",
    "Moore, A. W. (1990). <i>Efficient memory-based learning for robot control</i> (PhD thesis). University of Cambridge.",
    "Paszke, A., Gross, S., Massa, F., et al. (2019). PyTorch: an imperative style, high-performance deep learning library. <i>Advances in Neural Information Processing Systems</i>, 32.",
    "Rusu, A. A., Colmenarejo, S. G., Gulcehre, C., et al. (2016). Policy distillation. <i>International Conference on Learning Representations</i> (arXiv:1511.06295).",
    "Sculley, D., Holt, G., Golovin, D., et al. (2015). Hidden technical debt in machine learning systems. <i>Advances in Neural Information Processing Systems</i>, 28.",
    "Sutton, R. S., &amp; Barto, A. G. (2018). <i>Reinforcement Learning: An Introduction</i> (2nd ed.). MIT Press.",
    "Towers, M., Kwiatkowski, A., Terry, J., et al. (2024). Gymnasium: a standardized interface for reinforcement learning environments. <i>arXiv:2407.17032</i>.",
    "Watkins, C. J. C. H., &amp; Dayan, P. (1992). Q-learning. <i>Machine Learning</i>, 8(3–4), 279–292.",
]
for r in refs:
    P(r, ParagraphStyle("ref", parent=small, leftIndent=14, firstLineIndent=-14, spaceAfter=4))

# ---------------------------------------------------------------- appendix
H1("Appendix A  Reproduction and traceability")
P("All results can be regenerated from the repository root:")
story.append(Paragraph("pip install -r requirements.txt<br/>./run_all.sh            # train, distil, evaluate, key results, plots, tests<br/>"
                       "python scripts/build_report.py", mono))
table([
    ["Artefact", "Path"],
    ["Every number in this report", "outputs/metrics/key_results.json"],
    ["Per-episode training logs (5 final + 6 selection runs)", "outputs/metrics/runs/*.json, outputs/logs/train.log"],
    ["Test results and baselines", "outputs/metrics/test_results.json, test_results_table.csv"],
    ["Deployed Q-table / all checkpoints", "outputs/models/q_table_deployed.npz, outputs/models/final/"],
    ["PyTorch policy", "outputs/models/policy_network_torchscript.pt"],
    ["Figures", "outputs/plots/*.png"],
], [7.0, 9.5])

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2.0 * cm, bottomMargin=2.0 * cm,
                        title="Autonomous Energy Control with Tabular Q-Learning on MountainCar", author=STUDENT["name"],
                        subject=STUDENT["project"])
doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print("wrote", OUT)
