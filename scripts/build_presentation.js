/*
 * Builds presentation/MountainCar_Presentation.pptx and presentation/speaker_notes.md.
 * All numbers are read from outputs/metrics/key_results.json and outputs/metrics/runs/.
 * Usage (from repo root):  node scripts/build_presentation.js
 * Requires: pptxgenjs, react, react-dom, react-icons, sharp (npm install pptxgenjs react react-dom react-icons sharp)
 */
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");

const ROOT = path.resolve(__dirname, "..");
const K = JSON.parse(fs.readFileSync(path.join(ROOT, "outputs/metrics/key_results.json"), "utf8"));
const PLOTS = path.join(ROOT, "outputs/plots");
const ASSETS = path.join(ROOT, "presentation/assets");
const OUT = path.join(ROOT, "presentation/MountainCar_Presentation.pptx");
const NOTES_MD = path.join(ROOT, "presentation/speaker_notes.md");
const APPLY_THEME = process.env.PPTX_APPLY_THEME || "/mnt/skills/public/pptx/scripts/apply_theme.js";

// ------------------------------------------------------------------ numbers
const T = K.test, P = T.policies;
const dep = P.q_learning_deployed, rnd = P.random, rule = P.energy_pump_heuristic, mlp = P.pytorch_distilled_policy, right = P.always_right;
const agg = T.q_learning_across_5_seeds, HP = K.hyperparameters, PT = K.pytorch_policy, VIS = K.deployed_q_table_visited_cells;
const firstSucc = K.training_milestones.map((m) => m.first_successful_training_episode);
const f1 = (x) => x.toFixed(1), pct = (x) => `${(100 * x).toFixed(0)}%`;
const fmt = (x) => x.toLocaleString("en-US");
const lat = T.inference_latency_microseconds;
const unvisited = VIS.total - VIS.visited;

// ------------------------------------------------------------------ theme
const THEME = {
  name: "Energy Control",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B1F24", lt1: "FFFFFF", dk2: "0F2A3D", lt2: "EEF3F7",
    accent1: "F2A600", accent2: "257DE0", accent3: "00A88A", accent4: "F47230",
    accent5: "6A4CE2", accent6: "8A9BA8", hlink: "257DE0", folHlink: "6A4CE2",
  },
};
const HEX = { navy: "0F2A3D", ink: "1B1F24", ink2: "5B6670", blue: "257DE0", orange: "F47230", teal: "00B894",
              violet: "6A4CE2", gray: "9A9A9A", amber: "F2A600", ice: "EEF3F7", grid: "E3E8EE", red: "D64545" };

async function icon(Comp, color, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + color, size: String(size) }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

function imageSize(file) {
  // PNG width/height from IHDR
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}

function movingAverage(values, window) {
  const out = []; let sum = 0;
  for (let i = 0; i < values.length; i++) {
    sum += values[i]; if (i >= window) sum -= values[i - window];
    out.push(sum / Math.min(i + 1, window));
  }
  return out;
}

// ------------------------------------------------------------------ speaker script
const SCRIPT = [
  { title: "Title and project overview", time: "0:45", text:
`Good morning. My name is Vikram Surendar, and this is my individual project: autonomous energy control with reinforcement learning.
The picture is MountainCar: a car whose engine is too weak to drive straight up the hill. The only way to reach the flag is to drive away from it first, build momentum, and then climb.
In the next ten minutes I will show how a simple Q-learning agent learned that strategy, what I actually measured, and, as the assignment emphasises, how such an agent would be deployed, monitored and governed in a real energy system.` },
  { title: "Real-world use case", time: "1:00", text:
`Why does a toy car matter for energy control? Because this structure is common in industry.
The car stands for any asset whose state we change with limited power: a motor bringing a heavy load up to speed, a battery's state of charge, or an energy storage system. The hill is the operational target we cannot reach by brute force: rated speed, or a full battery before the evening peak.
The key property is delayed reward. The correct first move, driving away from the goal, looks wrong in the short term and only pays off later. It is like charging storage when energy is cheap: the value appears at the end of the cycle. A controller that judges every step in isolation never finds this strategy, and that is exactly the problem reinforcement learning is built for.` },
  { title: "RL formulation", time: "1:10", text:
`Here is the RL problem, side by side with its real-system meaning. The agent is the controller. The environment is the Gymnasium MountainCar-v0 simulator; in practice, a digital twin. The state is position and velocity; in a plant, sensor readings. There are three actions, push left, no push and push right, which map to actuator commands. An episode is one climb attempt of at most 200 steps, which maps to one control cycle.
The reward is the important part: minus one for every step, and nothing else. I did not add any reward shaping. So until the agent reaches the flag for the first time, every episode looks identical, minus 200, with no hint which direction is better. In my runs, the first success came only after about ${fmt(Math.round(firstSucc.reduce((a, b) => a + b) / firstSucc.length / 100) * 100)} episodes. That sparse, delayed reward is what makes the problem hard, and also what makes it realistic.` },
  { title: "Algorithm and methodology", time: "1:15", text:
`Following the assignment's advice to keep the model simple, I used tabular Q-learning. The continuous state is cut into a ${HP.position_bins} by ${HP.velocity_bins} grid, so the table has ${fmt(PT.q_table_entries)} values: for every cell and action, how good it is in the long run.
Three settings control learning. Exploration is epsilon-greedy: epsilon starts at 1, fully random, and decays to 0.01 over the first half of training. The table starts at zero, which is optimistic because every real return is negative, so untried actions look attractive. The learning rate alpha is ${HP.learning_rate}, and the discount factor gamma is ${HP.discount_factor}, an effective horizon of about 100 steps, long enough to value a distant goal.
On the right is the methodology. Separate seed ranges work like data splits: training seeds, 100 validation start states for every decision, and 500 test start states used only once, at the end.
And PyTorch: the Q-learning itself is NumPy, and I do not claim otherwise. PyTorch has one clear job: distilling the learned table into a small neural network for edge deployment.` },
  { title: "Training and experimental setup", time: "0:50", text:
`The setup: five independent training runs of ${fmt(HP.n_episodes)} episodes each, about ${(K.mean_total_env_steps / 1e6).toFixed(1)} million simulator steps and about ${Math.round(K.mean_training_time_seconds)} seconds of CPU time per run.
Before that, a deliberately small selection: three candidates, compared only on validation. All three solved every validation episode; the two 20 by 20 versions were practically tied, and the 40 by 40 grid was slower, because it has four times as many states to explore.
For comparison I evaluated three non-learning controllers on the same test start states: a random policy, a naive always-push-right controller, and a one-line physics rule.` },
  { title: "Actual results and learning curve", time: "1:15", text:
`These are the actual results. On the left, the learning curve over five seeds. For roughly 2,700 episodes it is flat at minus 200: the agent has not found the goal yet. Once it does, the value propagates backwards and performance climbs.
On the held-out test, all five trained agents reached the goal in 100 percent of ${T.n_episodes} episodes, averaging ${f1(agg.mean_length.mean)} steps, plus or minus ${f1(agg.mean_length.std)} across seeds. The random policy: zero percent. Always pushing right: also zero. The direct approach simply does not work.
And one honest result: the physics rule, push in the direction you are moving, needed only ${f1(rule.mean_length)} steps, faster than the deployed table at ${f1(dep.mean_length)}. On a toy problem, a domain expert can beat a coarse learner. I do not hide that; I use the rule in the design as a safe fallback controller.` },
  { title: "Learned behaviour and interpretation", time: "1:00", text:
`What did the agent actually learn? On the left is one test episode. The car rocks gently, then deliberately drives left to about minus 1.07, high on the opposite slope, and releases that energy for the final climb.
On the right is the learned action map: blue is push right, orange push left. Broadly, the agent pushes in the direction it is already moving. It rediscovered the energy-pumping principle without being told any physics.
Two details matter for deployment. The white cells were never visited in training, ${unvisited} of ${VIS.total}, so there the action is effectively arbitrary. And the PyTorch network trained to imitate the table agreed with it on ${pct(T.pytorch_action_agreement_on_test_states)} of test states, yet also solved every test episode, in ${f1(mlp.mean_length)} steps.` },
  { title: "System architecture and deployment", time: "1:15", text:
`Now the system around the model. Training happens offline, in the simulator, on a cloud or on-premises server, never on the real asset. The result is a versioned policy: the Q-table and the TorchScript network, with their metrics. Only an approved release is deployed.
Inference runs at the edge, next to the equipment, because control must not depend on a network connection. On my machine one decision took about ${Math.round(lat.q_table_lookup)} microseconds for the table and ${Math.round(lat.pytorch_torchscript_mlp)} for the network, far below typical control cycles.
The policy never drives actuators directly. Every command passes a safety layer with hard limits, interlocks and the fallback rule. Updates are offline and gated: monthly re-validation, retraining only on a trigger, then shadow mode, canary and full rollout. No online learning on live equipment.` },
  { title: "Monitoring, ethics and risks", time: "1:30", text:
`Monitoring turns the evaluation metrics into production KPIs: success rate, cycle length, reward trend, and out-of-support states, meaning how often the plant visits cells the table never saw. If success falls below 95 percent, or cycle length rises 15 percent for two windows, we alert and retrain offline. If behaviour becomes unstable, the safety layer clips commands, the controller falls back to the rule, an operator is alarmed, and we roll back to the last approved version.
Four risk areas. Reward hacking, which we actually observed: the reward only counts steps, so the agent ignores how fast it hits the goal. In a battery that is like charging fast enough to overheat cells. Unsafe exploration: the agent needed roughly 540,000 failed steps before its first success, so learning stays in simulation. Operational failures, like sensor faults or unvisited states, are handled by input checks, out-of-support detection and the fallback. And human override: a hardware emergency stop, an auto-manual switch, and shadow mode before any autonomy.` },
  { title: "Conclusion and limitations", time: "0:50", text:
`To conclude. A simple Q-learning agent learned, from a sparse and delayed reward, to solve every held-out case where random and greedy controllers never succeed. It learned the core idea of delayed payoff: invest energy first, collect later.
The limitations are clear: this is a toy simulator, the policy is not deployable, a simple rule was faster, and tuning was minimal.
But the main lesson is the assignment's own: the model is the easy part. Value in real energy systems comes from the system around it: simulation-first training, validation gates, edge deployment behind a safety layer, monitoring, and humans in control. Thank you. I am happy to take questions.` },
];

// ------------------------------------------------------------------ build
async function build() {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
  pres.author = "Vikram Surendar";
  pres.title = "Autonomous Energy Control with Tabular Q-Learning (MountainCar)";
  pres.subject = "Project 1 — Autonomous Energy Control (MountainCar)";
  pres.company = "SRH University";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;
  const W = 13.333, M = 0.6;

  pres.defineSlideMaster({
    title: "DARK", background: { color: C.text2 },
    objects: [{ placeholder: { options: { name: "title", type: "title", x: M, y: 2.2, w: 7.2, h: 1.9, fontFace: THEME.headFontFace,
      fontSize: 40, bold: true, color: C.background1, valign: "top", align: "left", margin: 0 }, text: "" } }],
  });
  pres.defineSlideMaster({
    title: "CONTENT", background: { color: C.background1 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: M, y: 0.35, w: W - 2 * M, h: 0.85, fontFace: THEME.headFontFace,
        fontSize: 30, bold: true, color: C.text2, valign: "middle", margin: 0 }, text: "" } },
      { text: { text: "Vikram Surendar · Autonomous Energy Control (MountainCar)", options: { x: M, y: 7.05, w: 7, h: 0.3, fontSize: 10, color: C.accent6, margin: 0 } } },
    ],
    slideNumber: { x: W - M - 0.5, y: 7.05, w: 0.5, h: 0.3, fontSize: 10, color: C.accent6, align: "right" },
  });

  const notes = (slide, i) => slide.addNotes(`[${SCRIPT[i].title} — target ${SCRIPT[i].time}]\n\n${SCRIPT[i].text}`);
  const txt = (slide, text, o) => slide.addText(text, { isTextBox: true, margin: 0, fontFace: THEME.bodyFontFace, color: C.text1, ...o });
  const card = (slide, x, y, w, h, fill, name) => slide.addShape(pres.shapes.ROUNDED_RECTANGLE,
    { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.08, objectName: name });
  const iconCircle = async (slide, Comp, x, y, d, bg, fg, name) => {
    slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: bg }, line: { color: bg }, objectName: name + " circle" });
    slide.addImage({ data: await icon(Comp, fg), x: x + d * 0.24, y: y + d * 0.24, w: d * 0.52, h: d * 0.52, objectName: name + " icon" });
  };
  const fitImage = (slide, file, x, y, maxW, maxH, name) => {
    const { w, h } = imageSize(file); const r = Math.min(maxW / w, maxH / h);
    const iw = w * r, ih = h * r;
    slide.addImage({ path: file, x: x + (maxW - iw) / 2, y: y + (maxH - ih) / 2, w: iw, h: ih, objectName: name, altText: name });
    return { x: x + (maxW - iw) / 2, y: y + (maxH - ih) / 2, w: iw, h: ih };
  };

  // ---------------------------------------------------------------- 1 title
  pres.addSection({ title: "Overview" });
  let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Overview" });
  s.addText("Teaching a Weak Engine to Climb", { placeholder: "title" });
  txt(s, "Autonomous energy control with tabular Q-learning on Gymnasium MountainCar-v0",
      { x: M, y: 4.05, w: 6.6, h: 0.8, fontSize: 18, color: C.background2, italic: true });
  txt(s, [
    { text: "Vikram Surendar", options: { bold: true, breakLine: true } },
    { text: "Student ID 100007373 · SRH University", options: { breakLine: true } },
    { text: "Project 1 — Autonomous Energy Control (MountainCar) · Individual project" },
  ], { x: M, y: 5.35, w: 7.5, h: 1.1, fontSize: 14, color: C.background1, paraSpaceAfter: 4 });
  fitImage(s, path.join(ASSETS, "mountain_dark.png"), 7.6, 1.6, 5.3, 4.3, "MountainCar landscape illustration");
  notes(s, 0);

  // ---------------------------------------------------------------- 2 use case
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Overview" });
  s.addText("The hill is any target you cannot reach by brute force", { placeholder: "title" });
  fitImage(s, path.join(ASSETS, "mountain_light.png"), M, 1.45, 6.3, 3.6, "Back away to store energy, then release it to climb");
  txt(s, [
    { text: "Car  ", options: { bold: true, color: C.accent2 } }, { text: "= an asset with limited power (motor, battery, storage)", options: { breakLine: true } },
    { text: "Hill  ", options: { bold: true, color: C.accent2 } }, { text: "= the operational target: rated speed, target charge" },
  ], { x: M, y: 5.2, w: 6.3, h: 0.8, fontSize: 15, paraSpaceAfter: 6 });
  const uses = [
    [fa.FaCogs, "Machinery ramp-up", "Bring a heavy load to rated speed without overloading the drive"],
    [fa.FaBatteryHalf, "Battery management", "Charge when energy is cheap so capacity is ready for the peak"],
    [fa.FaBolt, "Energy-storage optimisation", "Pre-charge, pre-heat or pre-cool: pay now, benefit later"],
  ];
  for (let i = 0; i < uses.length; i++) {
    const y = 1.5 + i * 1.22;
    card(s, 7.3, y, 5.43, 1.05, THEME.colors.lt2, uses[i][1] + " card");
    await iconCircle(s, uses[i][0], 7.5, y + 0.2, 0.65, THEME.colors.dk2, THEME.colors.accent1, uses[i][1]);
    txt(s, [{ text: uses[i][1], options: { bold: true, fontSize: 16, breakLine: true } }, { text: uses[i][2], options: { fontSize: 13, color: C.text1 } }],
        { x: 8.35, y: y + 0.12, w: 4.25, h: 0.85, valign: "middle" });
  }
  card(s, 7.3, 5.2, 5.43, 1.45, THEME.colors.dk2, "Delayed reward callout");
  txt(s, [
    { text: "Delayed reward", options: { bold: true, fontSize: 17, color: C.accent1, breakLine: true } },
    { text: "The right first move looks wrong: driving away from the goal is penalised now and pays off only at the end of the cycle.", options: { fontSize: 14, color: C.background1 } },
  ], { x: 7.55, y: 5.32, w: 5.0, h: 1.25, valign: "middle" });
  notes(s, 1);

  // ---------------------------------------------------------------- 3 formulation
  pres.addSection({ title: "Approach" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Approach" });
  s.addText("RL formulation: from simulator to real system", { placeholder: "title" });
  const hdr = (t) => ({ text: t, options: { bold: true, color: THEME.colors.lt1, fill: { color: THEME.colors.dk2 } } });
  const rows = [
    [hdr("RL concept"), hdr("MountainCar-v0"), hdr("Real energy system")],
    ["Agent", "Controller (greedy policy of the Q-table)", "Control software"],
    ["Environment", "Gymnasium simulator", "Asset or its digital twin"],
    ["State", "Position, velocity", "Sensor readings"],
    ["Action", "Push left · no push · push right", "Actuator commands"],
    ["Reward", "−1 per step until the goal (sparse)", "Operational success"],
    ["Episode", "One climb attempt, ≤ 200 steps", "One control cycle"],
  ].map((r, i) => i === 0 ? r : r.map((c, j) => ({ text: c, options: { bold: j === 0, fill: { color: i % 2 ? "FFFFFF" : THEME.colors.lt2 } } })));
  s.addTable(rows, { x: M, y: 1.5, w: 7.6, colW: [1.7, 3.3, 2.6], fontSize: 14, fontFace: THEME.bodyFontFace, color: THEME.colors.dk1,
    border: { type: "solid", pt: 0.5, color: HEX.grid }, rowH: 0.6, valign: "middle", margin: [0.04, 0.1, 0.04, 0.1] });
  card(s, 8.6, 1.5, 4.13, 4.2, THEME.colors.lt2, "Sparse reward explanation");
  await iconCircle(s, fa.FaHourglassHalf, 8.85, 1.72, 0.7, THEME.colors.dk2, THEME.colors.accent1, "Sparse reward");
  txt(s, "Why the reward is hard", { x: 9.7, y: 1.8, w: 2.9, h: 0.55, fontSize: 17, bold: true, color: C.text2, valign: "middle" });
  txt(s, [
    { text: "No reward shaping: every step costs −1, the goal just ends the episode.", options: { bullet: true, breakLine: true } },
    { text: "Before the first success every episode scores exactly −200: no hint of direction.", options: { bullet: true, breakLine: true } },
    { text: `First success came only after ~${fmt(Math.min(...firstSucc))}–${fmt(Math.max(...firstSucc))} episodes.`, options: { bullet: true } },
  ], { x: 8.85, y: 2.65, w: 3.7, h: 2.6, fontSize: 14, paraSpaceAfter: 8, valign: "top" });
  txt(s, "Reward = −(steps to goal)", { x: 8.85, y: 4.95, w: 3.7, h: 0.5, fontSize: 16, bold: true, italic: true, color: C.accent2 });
  card(s, M, 6.0, W - 2 * M, 0.75, THEME.colors.dk2, "Delayed reward strip");
  txt(s, [{ text: "Delayed reward: ", options: { bold: true, color: C.accent1 } },
          { text: "the best first action (push left, away from the goal) pays off only many steps later; γ = 0.99 lets the agent value it.", options: { color: C.background1 } }],
      { x: M + 0.25, y: 6.05, w: W - 2 * M - 0.5, h: 0.65, fontSize: 14, valign: "middle" });
  notes(s, 2);

  // ---------------------------------------------------------------- 4 algorithm & methodology
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Approach" });
  s.addText("Tabular Q-learning with a leak-free evaluation protocol", { placeholder: "title" });
  txt(s, [
    { text: `${HP.position_bins} × ${HP.velocity_bins} grid × 3 actions = ${fmt(PT.q_table_entries)} Q-values`, options: { bold: true, breakLine: true } },
    { text: "Each step: move Q(s, a) towards  r + γ · max Q(s′, a′)", options: { color: C.text1 } },
  ], { x: M, y: 1.45, w: 6.3, h: 0.85, fontSize: 16 });
  const hps = [
    ["ε-greedy exploration", "1.0 → 0.01; optimistic start Q = 0", HEX.blue],
    ["Learning rate α", `${HP.learning_rate} — step size of each update`, HEX.teal],
    ["Discount factor γ", `${HP.discount_factor} — ≈100-step planning horizon`, HEX.amber],
  ];
  hps.forEach(([t, d, col], i) => {
    const y = 2.5 + i * 0.95;
    card(s, M, y, 6.3, 0.8, THEME.colors.lt2, t);
    s.addShape(pres.shapes.OVAL, { x: M + 0.2, y: y + 0.24, w: 0.32, h: 0.32, fill: { color: col }, line: { color: col }, objectName: t + " marker" });
    txt(s, [{ text: t + "   ", options: { bold: true } }, { text: d }], { x: M + 0.7, y: y + 0.08, w: 5.45, h: 0.64, fontSize: 15, valign: "middle" });
  });
  card(s, M, 5.45, 6.3, 1.25, "F1EEFD", "PyTorch role");
  txt(s, [
    { text: "Where PyTorch fits", options: { bold: true, color: C.accent5, breakLine: true } },
    { text: `Q-learning runs in NumPy. PyTorch distils the table into a ${fmt(PT.n_parameters)}-parameter MLP for edge deployment — supervised imitation, not RL, not DQN.` },
  ], { x: M + 0.25, y: 5.55, w: 5.85, h: 1.05, fontSize: 14, valign: "middle" });
  // seed protocol flow
  txt(s, "Seed protocol = data splits", { x: 7.45, y: 1.45, w: 5.3, h: 0.45, fontSize: 18, bold: true, color: C.text2 });
  const steps = [
    ["TRAIN", "Seeds 0–4 (final), 100–101 (selection)", "Learning with exploration", HEX.blue],
    ["VALIDATE", "100 start states (10000–10099)", "Pick config & checkpoint", HEX.teal],
    ["TEST", `${T.n_episodes} held-out start states (20000–20499)`, "Used once, after all choices", HEX.orange],
  ];
  for (let i = 0; i < steps.length; i++) {
    const y = 2.05 + i * 1.5;
    card(s, 7.45, y, 5.28, 1.15, THEME.colors.lt2, steps[i][0] + " step");
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 7.6, y: y + 0.2, w: 1.45, h: 0.75, fill: { color: steps[i][3] }, line: { color: steps[i][3] }, rectRadius: 0.06, objectName: steps[i][0] + " tag" });
    txt(s, steps[i][0], { x: 7.6, y: y + 0.2, w: 1.45, h: 0.75, fontSize: 15, bold: true, color: C.background1, align: "center", valign: "middle" });
    txt(s, [{ text: steps[i][1], options: { bold: true, breakLine: true } }, { text: steps[i][2] }], { x: 9.25, y: y + 0.12, w: 3.4, h: 0.92, fontSize: 13.5, valign: "middle" });
    if (i < 2) s.addShape(pres.shapes.DOWN_ARROW, { x: 9.95, y: y + 1.17, w: 0.3, h: 0.3, fill: { color: HEX.ink2 }, line: { color: HEX.ink2 }, objectName: "flow arrow " + i });
  }
  notes(s, 3);

  // ---------------------------------------------------------------- 5 setup
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Approach" });
  s.addText("Training and experimental setup", { placeholder: "title" });
  const stats = [
    ["5", "independent training seeds"], [fmt(HP.n_episodes), "episodes per run"],
    [`${(K.mean_total_env_steps / 1e6).toFixed(1)} M`, "simulator steps per run"], [`${Math.round(K.mean_training_time_seconds)} s`, "CPU time per run"],
  ];
  stats.forEach(([v, l], i) => {
    const x = M + i * 3.07;
    card(s, x, 1.5, 2.85, 1.55, THEME.colors.lt2, l);
    txt(s, v, { x: x + 0.2, y: 1.6, w: 2.45, h: 0.85, fontSize: 40, bold: true, color: C.accent2, fontFace: THEME.headFontFace, valign: "middle" });
    txt(s, l, { x: x + 0.2, y: 2.45, w: 2.45, h: 0.45, fontSize: 14, color: C.text1 });
  });
  txt(s, "Hyperparameter selection (validation only)", { x: M, y: 3.4, w: 6.5, h: 0.45, fontSize: 18, bold: true, color: C.text2 });
  const selRows = [[hdr("Candidate"), hdr("Val. success"), hdr("Val. reward")]];
  K.selection.candidates.forEach((c, i) => {
    const sel = c.name === K.selection.selected;
    const label = `${c.position_bins}×${c.velocity_bins} grid, α = ${c.learning_rate}${sel ? "  ✔ selected" : ""}`;
    selRows.push([label, pct(c.validation_success_rate_mean), c.validation_mean_reward_mean.toFixed(1)]
      .map((t) => ({ text: t, options: { bold: sel, fill: { color: i % 2 ? THEME.colors.lt2 : "FFFFFF" } } })));
  });
  s.addTable(selRows, { x: M, y: 3.95, w: 6.5, colW: [3.5, 1.5, 1.5], fontSize: 14, fontFace: THEME.bodyFontFace, color: THEME.colors.dk1,
    border: { type: "solid", pt: 0.5, color: HEX.grid }, rowH: 0.5, valign: "middle", margin: [0.04, 0.1, 0.04, 0.1] });
  txt(s, "20×20 candidates tie within 0.1 steps; the 40×40 grid has 4× more cells to explore in the same budget.",
      { x: M, y: 6.1, w: 6.5, h: 0.6, fontSize: 13, italic: true, color: C.accent6 });
  txt(s, "Reference controllers (same 500 test start states)", { x: 7.45, y: 3.4, w: 5.3, h: 0.45, fontSize: 18, bold: true, color: C.text2 });
  const refs = [
    [fa.FaRandom, "Random policy", "required baseline", HEX.orange],
    [fa.FaArrowRight, "Always push right", "naïve greedy controller", HEX.gray],
    [fa.FaWaveSquare, "Push with velocity", "one-line physics rule (not RL)", HEX.teal],
  ];
  for (let i = 0; i < refs.length; i++) {
    const y = 3.98 + i * 0.85;
    await iconCircle(s, refs[i][0], 7.45, y, 0.62, refs[i][3], "FFFFFF", refs[i][1]);
    txt(s, [{ text: refs[i][1] + "  ", options: { bold: true } }, { text: refs[i][2], options: { color: C.accent6 } }],
        { x: 8.25, y, w: 4.5, h: 0.62, fontSize: 15, valign: "middle" });
  }
  notes(s, 4);

  // ---------------------------------------------------------------- 6 results
  pres.addSection({ title: "Results" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("All learned policies solve 100% of held-out cases", { placeholder: "title" });
  const runFiles = fs.readdirSync(path.join(ROOT, "outputs/metrics/runs")).filter((f) => f.startsWith("final_")).sort();
  const curves = runFiles.map((f) => movingAverage(JSON.parse(fs.readFileSync(path.join(ROOT, "outputs/metrics/runs", f), "utf8").replace(/\bNaN\b/g, "null")).episode_rewards, 100));
  const idx = []; for (let e = 99; e < curves[0].length; e += 100) idx.push(e);
  const labels = idx.map((e) => String(e + 1));
  const mean = idx.map((e) => curves.reduce((a, c) => a + c[e], 0) / curves.length);
  const lo = idx.map((e) => Math.min(...curves.map((c) => c[e])));
  const hi = idx.map((e) => Math.max(...curves.map((c) => c[e])));
  const chartText = { catAxisLabelColor: HEX.ink2, valAxisLabelColor: HEX.ink2, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 11, valAxisLabelFontSize: 11, titleFontFace: "+mn-lt", legendFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
    titleColor: HEX.navy, titleFontSize: 14, valGridLine: { color: HEX.grid, size: 0.75 }, catGridLine: { style: "none" } };
  s.addChart(pres.charts.LINE, [
    { name: "Worst seed", labels, values: lo.map((v) => -v) }, { name: "Best seed", labels, values: hi.map((v) => -v) },
    { name: "Q-learning, mean of 5 seeds", labels, values: mean.map((v) => -v) },
    { name: `Random policy (${rnd.mean_length.toFixed(0)})`, labels, values: labels.map(() => rnd.mean_length) },
  ], { x: M, y: 1.35, w: 7.4, h: 4.45, ...chartText, showTitle: true, title: "Training: steps per episode (100-episode moving avg.; reward = −steps)",
    chartColors: ["B8D3F5", "B8D3F5", HEX.blue, HEX.orange], lineSize: 2, lineDataSymbol: "none",
    valAxisMinVal: 100, valAxisMaxVal: 210, valAxisMajorUnit: 20, valAxisTitle: "Steps (lower is better)", showValAxisTitle: true,
    valAxisTitleFontSize: 11, valAxisTitleColor: HEX.ink2, catAxisTitle: "Training episode", showCatAxisTitle: true,
    catAxisTitleFontSize: 11, catAxisTitleColor: HEX.ink2, catAxisLabelFrequency: 20, catAxisLabelRotate: 0, showLegend: true, legendPos: "b", legendFontSize: 11,
    objectName: "Learning curve chart" });
  const barNames = ["Random", "Always right", "Velocity rule", "Q-learning", "PyTorch MLP"];
  const barVals = [rnd, right, rule, dep, mlp].map((p) => Number(p.mean_length.toFixed(1)));
  s.addChart(pres.charts.BAR, [{ name: "Mean steps to goal", labels: barNames, values: barVals }], {
    x: 8.2, y: 1.35, w: 4.55, h: 3.35, barDir: "bar", ...chartText, showTitle: true, title: "Test: mean steps (lower is better)",
    chartColors: [HEX.orange, HEX.gray, HEX.teal, HEX.blue, HEX.violet], showValue: true, dataLabelPosition: "outEnd",
    dataLabelColor: HEX.ink, dataLabelFontSize: 11, dataLabelFormatCode: "0.0", valAxisMinVal: 0, valAxisMaxVal: 240, valAxisHidden: true, valGridLine: { style: "none" },
    catAxisOrientation: "maxMin", showLegend: false, barGapWidthPct: 45, objectName: "Test comparison chart" });
  const kpis = [[pct(agg.success_rate.mean), "success, all 5 seeds", C.accent2], [pct(rnd.success_rate), "random policy", C.accent4],
                [`${f1(agg.mean_length.mean)}±${f1(agg.mean_length.std)}`, "steps, 5 seeds", C.accent2]];
  kpis.forEach(([v, l, col], i) => {
    const x = 8.2 + i * 1.55;
    card(s, x, 4.85, 1.45, 1.05, THEME.colors.lt2, l);
    txt(s, v, { x: x + 0.05, y: 4.9, w: 1.35, h: 0.55, fontSize: i === 2 ? 17 : 22, bold: true, color: col, align: "center", valign: "middle" });
    txt(s, l, { x: x + 0.05, y: 5.42, w: 1.35, h: 0.42, fontSize: 10.5, color: C.text1, align: "center", valign: "top" });
  });
  card(s, M, 6.0, W - 2 * M, 0.75, "FFF6E0", "Honest finding");
  txt(s, [{ text: "Honest finding: ", options: { bold: true, color: "9A6700" } },
          { text: `the one-line rule “push with velocity” (${f1(rule.mean_length)} steps) beats the deployed Q-table (${f1(dep.mean_length)}). We keep it as the safety fallback.` }],
      { x: M + 0.25, y: 6.05, w: W - 2 * M - 0.5, h: 0.65, fontSize: 14, valign: "middle" });
  notes(s, 5);

  // ---------------------------------------------------------------- 7 behaviour
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("The agent learned to invest energy before collecting it", { placeholder: "title" });
  fitImage(s, path.join(PLOTS, "test_episode_trajectory.png"), M, 1.35, 5.9, 4.3, "Test episode trajectory");
  fitImage(s, path.join(PLOTS, "policy_map.png"), 6.75, 1.35, 6.0, 2.75, "Learned action map and value function");
  const take = [
    ["Momentum first.", " The car swings left to about −1.07 before the final climb."],
    ["Rediscovered physics.", " Mostly push right when moving right, left when moving left."],
    [`${unvisited} of ${VIS.total} cells never visited`, " → arbitrary actions there: monitor for out-of-support states."],
    [`PyTorch MLP agrees on ${pct(T.pytorch_action_agreement_on_test_states)}`, ` of test states and solves all of them (${f1(mlp.mean_length)} steps).`],
  ];
  txt(s, take.map(([b, t], i) => ({ text: b, options: { bold: true, bullet: true, breakLine: false } })).flatMap((x, i) =>
      [x, { text: take[i][1], options: { breakLine: i < take.length - 1 } }]),
      { x: 6.85, y: 4.25, w: 5.85, h: 2.5, fontSize: 14, paraSpaceAfter: 7, valign: "top" });
  txt(s, "Left: one held-out test episode (position and actions over time).", { x: M, y: 5.8, w: 5.9, h: 0.4, fontSize: 11, italic: true, color: C.accent6 });
  notes(s, 6);

  // ---------------------------------------------------------------- 8 architecture
  pres.addSection({ title: "System" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "System" });
  s.addText("Simulator → Training → Policy → Deployment", { placeholder: "title" });
  fitImage(s, path.join(PLOTS, "system_architecture.png"), M + 0.4, 1.3, W - 2 * M - 0.8, 4.3, "System architecture diagram");
  const chips = [
    [fa.FaServer, "Training: offline", "Simulator only, cloud / on-prem; validation gate"],
    [fa.FaMicrochip, "Inference: edge", `≈${Math.round(lat.q_table_lookup)} µs table, ≈${Math.round(lat.pytorch_torchscript_mlp)} µs MLP per decision`],
    [fa.FaSyncAlt, "Updates: gated", "Monthly re-validation; retrain on trigger; shadow → canary"],
  ];
  for (let i = 0; i < chips.length; i++) {
    const x = M + i * 4.1;
    card(s, x, 5.75, 3.9, 1.0, THEME.colors.lt2, chips[i][1]);
    await iconCircle(s, chips[i][0], x + 0.15, 5.93, 0.62, THEME.colors.dk2, THEME.colors.accent1, chips[i][1]);
    txt(s, [{ text: chips[i][1], options: { bold: true, breakLine: true } }, { text: chips[i][2], options: { fontSize: 12 } }],
        { x: x + 0.9, y: 5.8, w: 2.9, h: 0.9, fontSize: 14, valign: "middle" });
  }
  notes(s, 7);

  // ---------------------------------------------------------------- 9 monitoring & ethics
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "System" });
  s.addText("Monitoring, ethics and operational risk", { placeholder: "title" });
  card(s, M, 1.4, 4.4, 5.35, THEME.colors.dk2, "Monitoring panel");
  txt(s, "Production KPIs → actions", { x: M + 0.25, y: 1.55, w: 3.95, h: 0.45, fontSize: 17, bold: true, color: C.accent1 });
  txt(s, [
    { text: "Success rate < 95% (ref. 100%)", options: { bullet: true, breakLine: true } },
    { text: `Cycle length +15% (ref. ${f1(dep.mean_length)} steps)`, options: { bullet: true, breakLine: true } },
    { text: "Falling reward trend", options: { bullet: true, breakLine: true } },
    { text: `Out-of-support states (${unvisited}/${VIS.total} cells unseen)`, options: { bullet: true, breakLine: true } },
    { text: "→ alert, retrain offline", options: { bold: true, color: C.accent1, breakLine: true } },
    { text: "Unstable? Safety layer clips → fallback rule → operator alarm → roll back to last approved version", options: { color: C.background1 } },
  ], { x: M + 0.25, y: 2.2, w: 3.95, h: 4.4, fontSize: 16, color: C.background1, paraSpaceAfter: 14, valign: "top" });
  const risks = [
    [fa.FaBullseye, "Reward hacking", `Observed: arrival speed is not rewarded (mean ${dep.mean_arrival_velocity.toFixed(3)}). Battery analogue: overheating fast charge.`, "Constraints in the objective; monitor side effects"],
    [fa.FaDiceFive, "Unsafe exploration", "~540,000 failed steps before the first success.", "Learn only in simulation; action shielding"],
    [fa.FaExclamationTriangle, "Operational failures", "Sensor faults, sim-to-real gap, unvisited states.", "Input checks, out-of-support alarm, fallback"],
    [fa.FaHandPaper, "Human override", "Operator must be able to stop the controller instantly.", "Hardware e-stop, AUTO/MANUAL, shadow mode"],
  ];
  for (let i = 0; i < risks.length; i++) {
    const x = 5.25 + (i % 2) * 3.8, y = 1.4 + Math.floor(i / 2) * 2.75;
    card(s, x, y, 3.6, 2.55, THEME.colors.lt2, risks[i][1]);
    await iconCircle(s, risks[i][0], x + 0.18, y + 0.18, 0.55, HEX.red, "FFFFFF", risks[i][1]);
    txt(s, risks[i][1], { x: x + 0.85, y: y + 0.18, w: 2.6, h: 0.55, fontSize: 16, bold: true, color: C.text2, valign: "middle" });
    txt(s, [{ text: risks[i][2], options: { breakLine: true } }, { text: "Mitigation: ", options: { bold: true, color: C.accent3 } }, { text: risks[i][3] }],
        { x: x + 0.2, y: y + 0.88, w: 3.25, h: 1.6, fontSize: 14, paraSpaceAfter: 8, valign: "top" });
  }
  notes(s, 8);

  // ---------------------------------------------------------------- 10 conclusion
  pres.addSection({ title: "Conclusion" });
  s = pres.addSlide({ masterName: "DARK", sectionTitle: "Conclusion" });
  s.addText("The model is the easy part", { placeholder: "title" });
  txt(s, [
    { text: `Q-learning solved ${pct(dep.success_rate)} of ${T.n_episodes} held-out cases from a sparse, delayed reward; random and greedy control: ${pct(rnd.success_rate)}.`, options: { bullet: true, breakLine: true } },
    { text: "It learned delayed payoff: invest energy first, collect later.", options: { bullet: true, breakLine: true } },
    { text: "Real value comes from the system: simulation-first training, validation gates, edge deployment behind a safety layer, monitoring, humans in control.", options: { bullet: true } },
  ], { x: M, y: 3.35, w: 7.0, h: 2.6, fontSize: 16, color: C.background1, paraSpaceAfter: 10, valign: "top" });
  card(s, 8.1, 2.2, 4.63, 3.75, "17384F", "Limitations");
  txt(s, "Limitations", { x: 8.35, y: 2.35, w: 4.2, h: 0.5, fontSize: 18, bold: true, color: C.accent1 });
  txt(s, [
    { text: "Toy simulator; the policy is not deployable", options: { bullet: true, breakLine: true } },
    { text: `A one-line rule was faster (${f1(rule.mean_length)} vs ${f1(dep.mean_length)} steps)`, options: { bullet: true, breakLine: true } },
    { text: "Coarse 20×20 grid; minimal tuning", options: { bullet: true, breakLine: true } },
    { text: "PyTorch used for distillation only; no DQN", options: { bullet: true, breakLine: true } },
    { text: "Deployment & monitoring are designs, not built infrastructure", options: { bullet: true } },
  ], { x: 8.35, y: 2.95, w: 4.2, h: 2.9, fontSize: 15, color: C.background1, paraSpaceAfter: 8, valign: "top" });
  txt(s, "Thank you — questions welcome", { x: M, y: 6.3, w: 7, h: 0.5, fontSize: 16, italic: true, color: C.accent1 });
  notes(s, 9);

  await pres.writeFile({ fileName: OUT });
  const { applyTheme } = require(APPLY_THEME);
  await applyTheme(OUT, THEME);

  // ---------------------------------------------------------------- speaker_notes.md
  const toSec = (t) => { const [m, s2] = t.split(":").map(Number); return m * 60 + s2; };
  const total = SCRIPT.reduce((a, x) => a + toSec(x.time), 0);
  const words = SCRIPT.reduce((a, x) => a + x.text.split(/\s+/).length, 0);
  let md = `# Speaker Script — MountainCar Autonomous Energy Control\n\nPresenter: Vikram Surendar (100007373) · SRH University · Project 1\n\n`;
  md += `Target duration: **${Math.floor(total / 60)} min ${total % 60} s** (hard limit 12 min). Script length: ${words} words (≈ ${(words / 140).toFixed(1)} min at 140 words/min).\n\n`;
  md += `## Timing plan\n\n| # | Slide | Target | Cumulative |\n|---|---|---|---|\n`;
  let cum = 0;
  SCRIPT.forEach((x, i) => { cum += toSec(x.time); md += `| ${i + 1} | ${x.title} | ${x.time} | ${Math.floor(cum / 60)}:${String(cum % 60).padStart(2, "0")} |\n`; });
  md += `\nTips: pause after the delayed-reward point (slide 2) and before the honest finding (slide 6). If running late, shorten slide 5 to one sentence; never skip slides 8–9 (system thinking is the main assessment criterion).\n\n## Full script\n\n`;
  SCRIPT.forEach((x, i) => { md += `### Slide ${i + 1} — ${x.title} (${x.time})\n\n${x.text}\n\n`; });
  md += `## Likely questions (short answers)\n\n`;
  md += `- **Why not DQN?** The assignment allows Q-learning or DQN and values a simple agent with strong system thinking; the 2-D state is handled well by a table. DQN was optional bonus work and was not attempted.\n`;
  md += `- **Where exactly is PyTorch used?** Only to distil the learned Q-table into a ${fmt(PT.n_parameters)}-parameter MLP (supervised), exported as TorchScript. The RL itself is NumPy.\n`;
  md += `- **Why is the rule better than RL?** The toy problem is fully understood; a domain rule fits it almost perfectly. RL pays off where no such rule exists or objectives are multi-dimensional.\n`;
  md += `- **How do you know there is no test leakage?** Disjoint seed ranges (unit-tested); all decisions used validation seeds; test seeds were evaluated once at the end.\n`;
  md += `- **Why did the MLP do better than the table it imitates?** Observed (${f1(mlp.mean_length)} vs ${f1(dep.mean_length)} steps); likely smoothing of the blocky table, but not tested further.\n`;
  fs.writeFileSync(NOTES_MD, md);
  console.log("wrote", OUT, "and", NOTES_MD, `| target ${total}s, ${words} words`);
}

build().catch((e) => { console.error(e); process.exit(1); });
