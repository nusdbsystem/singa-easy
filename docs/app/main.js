// The page. Without a server it shows the recorded answers in data.json; with `python -m src.server` it can also
// classify uploaded images and serve requests on the GPU.
import { serveAlone, serveByImage, serveOnline, correctedAccuracy } from "./scheduler.js";

const $ = id => document.getElementById(id);
const COLORS = ["var(--m0)", "var(--m1)", "var(--m2)", "var(--m3)"];
const percent = (value, digits = 1) => (100 * value).toFixed(digits) + " %";
const thousands = value => Math.round(value).toLocaleString("en-US");

/** Create an element: el("div", { class: "x", onclick: f }, child, "text") */
function el(name, attributes = {}, ...children) {
  const svg = ["svg", "rect", "line", "path", "circle", "text", "g"].includes(name) && name !== "a";
  const node = svg ? document.createElementNS("http://www.w3.org/2000/svg", name) : document.createElement(name);
  for (const [key, value] of Object.entries(attributes)) {
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (value !== false && value != null) node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...children);
  return node;
}

async function ask(path, body) {
  const response = await fetch(path, body === undefined ? {} : { method: "POST", body });
  const answer = await response.json();
  if (!response.ok) throw new Error(answer.error || response.statusText);
  return answer;
}

/** Buttons of which one is pressed. */
function choices(parent, items, select) {
  const buttons = items.map(({ content, ...attributes }, index) => el("button", {
    type: "button", "aria-pressed": "false", ...attributes, onclick: () => press(index) }, content));
  function press(index) {
    buttons.forEach((button, i) => button.setAttribute("aria-pressed", String(i === index)));
    if (index >= 0) select(index);
  }
  parent.replaceChildren(...buttons);
  return press;
}

const data = await fetch("app/data.json").then(response => response.json());
const live = await ask("api/info").catch(() => null);                    // null on GitHub Pages
$("mode").textContent = live ? `Connected to ${live.run} on ${live.device}` : "Recorded answers and a simulated GPU";
$("mode").classList.toggle("live", Boolean(live));

// ------------------------------------------------------------------------------------------------ 1. diagnose an X-ray
const xray = { current: null, file: null, rate: 0 };

function showLayers(rate, color) {
  // four stages of the network; the channels in use are coloured
  const stages = [8, 16, 24, 32], left = [0, 78, 156, 234], svg = $("layers");
  svg.replaceChildren();
  stages.forEach((channels, stage) => {
    const perColumn = 8, columns = channels / perColumn, used = Math.round(channels * rate);
    for (let c = 0; c < channels; c++) {
      svg.append(el("rect", { x: left[stage] + (c % columns) * 13 + (4 - columns) * 6.5, y: Math.floor(c / columns) * 11.5, width: 11, height: 9.5, rx: 2.5,
        style: `fill:${c < used ? color : "#e4e9f1"}` }));
    }
    svg.append(el("text", { x: left[stage] + 32, y: 109, "text-anchor": "middle" }, `Stage ${stage + 1}`));
  });
}

async function showDiagnosis() {
  const { current, rate } = xray, answer = current?.answers?.[rate];
  if (!answer) return;
  const color = COLORS[rate], view = document.querySelector("input[name=view]:checked").value;
  $("rates").querySelectorAll("button").forEach(button => button.style.setProperty("--color", COLORS[button.dataset.index]));
  $("answer").style.setProperty("--color", color);
  $("answer").replaceChildren(el("b", {}, answer.label === "normal" ? "Normal" : "Pneumonia"),
    el("span", {}, `Probability ${percent(answer.probability)}`));
  const test = data.networks[data.run], facts = [
    ["Label in the dataset", current.truth ?? "unknown"],
    ["Time per image", `${(1000 * test.seconds[rate] / test.batch).toFixed(2)} ms`],
    ["Test accuracy", percent(test.accuracy[rate])],
    ["Speed", `${(test.seconds[0] / test.seconds[rate]).toFixed(1)} ×`]];
  $("facts").replaceChildren(...facts.map(([name, value]) => el("div", {}, el("dt", {}, name), el("dd", {}, value))));
  showLayers(data.rates[rate], color);
  if (view === "lime" && !answer.lime && live) {
    $("xray-note").textContent = "LIME classifies 400 variants of the image …";
    answer.lime = (await ask(`api/lime?rate=${answer.rate}`, xray.file)).lime;
    if (xray.current !== current || xray.rate !== rate) return;
  }
  $("xray-note").textContent = { heat: "Grad-CAM: warm regions raised the score of the answer.",
    lime: "LIME: the outlined parts speak for the answer.", none: "" }[view];
  $("heat").hidden = view === "none";
  if (view !== "none") $("heat").src = answer[view] ?? "";
}

const pressRate = choices($("rates"), data.rates.map((rate, i) => ({ content: String(rate), "data-index": i })), index => {
  xray.rate = index;
  showDiagnosis();
});
document.querySelectorAll("input[name=view]").forEach(input => input.addEventListener("change", showDiagnosis));

const pressExample = choices($("gallery"), data.xray.map((example, i) => ({
  content: el("img", { src: example.image, alt: `Chest X-ray ${i + 1}`, loading: "lazy" }) })), async index => {
  Object.assign(xray, { current: data.xray[index], file: null });
  $("picture").src = xray.current.image;
  $("picture").alt = `Chest X-ray ${index + 1}`;
  showDiagnosis();
});

/** File picker that is shown when a network is connected. */
function upload(id, handle) {
  $(id).hidden = !live;
  $(id).querySelector("input").addEventListener("change", async event => {
    const [file] = event.target.files;
    event.target.value = "";
    if (!file) return;
    try {
      await handle(file);
    } catch (error) {
      alert(error.message);
    }
  });
}
upload("upload", async file => {
  const answers = await ask("api/diagnose", file);
  Object.assign(xray, { current: { answers }, file });
  $("picture").src = URL.createObjectURL(file);
  $("picture").alt = "Uploaded X-ray";
  pressExample(-1);
  showDiagnosis();
});
pressRate(0);
pressExample(Math.max(0, data.xray.findIndex(example => example.truth === "pneumonia")));

// ------------------------------------------------------------------------------------------------ 2. objects in a picture
const detection = { current: null };
const OBJECT_COLORS = ["#33418f", "#2f7fc4", "#1f9a84", "#c98a0c", "#b23a6e", "#5f6b7e"];

function showObjects() {
  const { current } = detection;
  if (!current) return;
  const threshold = Number($("threshold").value), found = current.objects.filter(object => object.score >= threshold);
  $("threshold-text").textContent = percent(threshold, 0);
  const labels = [...new Set(current.objects.map(object => object.label))];
  const color = label => OBJECT_COLORS[labels.indexOf(label) % OBJECT_COLORS.length], named = new Set();
  $("boxes").replaceChildren(...found.map(({ label, score, box: [left, top, right, bottom] }) => el("div", {
    class: "box" + (top < 0.05 ? " inside" : ""), title: `${label} ${percent(score, 0)}`,
    style: `left:${100 * left}%;top:${100 * top}%;width:${100 * (right - left)}%;height:${100 * (bottom - top)}%;--color:${color(label)}` },
    named.has(label) ? "" : (named.add(label), el("span", {}, label)))));      // one name for every kind of object
  const counts = labels.map(label => [label, found.filter(object => object.label === label).length]).filter(([, n]) => n);
  $("objects").replaceChildren(...counts.map(([label, n]) => el("li", { style: `--color:${color(label)}` },
    el("i", { class: "dot" }), label, el("b", {}, String(n)))));
  if (!counts.length) $("objects").append(el("li", {}, "No object above this score"));
}
if (data.detection.length) {
  const pressPicture = choices($("pictures"), data.detection.map((example, i) => ({
    content: el("img", { src: example.image, alt: `Picture ${i + 1}`, loading: "lazy" }) })), index => {
    detection.current = data.detection[index];
    $("scene").src = detection.current.image;
    showObjects();
  });
  $("threshold").addEventListener("input", showObjects);
  upload("upload-scene", async file => {
    const objects = await ask("api/detect", file);
    detection.current = { objects };
    $("scene").src = URL.createObjectURL(file);
    pressPicture(-1);
    showObjects();
  });
  pressPicture(0);
} else {
  $("detect").hidden = true;
}

// ------------------------------------------------------------------------------------------------ 3. serve within the time budget
const network = () => data.networks[$("network").value];
$("network").append(...Object.entries(data.networks).map(([key, { title }]) => el("option", { value: key, selected: key === data.run }, title)));

/** Slider position 0..100 to a number of images; finer for small requests. */
function settings() {
  const net = network(), most = 1.25 * 8 / net.seconds.at(-1);
  const batches = Math.max(1, Math.round(most * (Number($("images").value) / 100) ** 1.5));
  return { net, batches, images: batches * net.batch, budget: Number($("budget").value), slowdown: 100 / Number($("speed").value) };
}

// the methods in the order of the lanes: two schedulers, then every sub-model alone
const SCHEDULERS = [["Scheduling by image", "var(--ink)"], ["Scheduler", "var(--accent)"]], S = SCHEDULERS.length;
const methodsOf = net => [...SCHEDULERS.keys(), ...net.rates.map((_, i) => S + i)];
const nameOf = (net, k) => k < S ? SCHEDULERS[k][0] : `Slice rate ${net.rates[k - S]}`;
const colorOf = k => k < S ? SCHEDULERS[k][1] : COLORS[k - S];

function simulate({ net, batches, budget, slowdown }) {
  return [serveByImage(net, batches, budget, slowdown), serveOnline(net, batches, budget, slowdown),
    ...net.rates.map((_, i) => serveAlone(net, i, batches, budget, slowdown))];
}

function buildLanes(net) {
  $("lanes").replaceChildren(...methodsOf(net).map(k => el("div", { class: k < S ? "lane main" : "lane" },
    el("div", { class: "name" }, k < S ? "" : el("i", { class: "dot", style: `--color:${colorOf(k)}` }), nameOf(net, k)),
    el("canvas", { role: "img", "aria-label": nameOf(net, k) }), el("div", { class: "value" }, el("b"), el("small")))));
}

/** Draw every lane at time `now` of the request. The width is the budget; every stripe is one mini-batch. */
function drawLanes(runs, { net, batches, budget }, now) {
  const style = getComputedStyle(document.documentElement);
  [...$("lanes").children].forEach((lane, k) => {
    const run = runs[k], canvas = lane.querySelector("canvas"), scale = window.devicePixelRatio || 1;
    const width = canvas.clientWidth, height = canvas.clientHeight, context = canvas.getContext("2d");
    if (canvas.width !== Math.round(width * scale)) canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    context.scale(scale, scale);
    context.fillStyle = "#e4e9f1";
    context.fillRect(0, 0, width, height);
    let begin = 0, correct = 0, done = 0;
    const gap = width / run.steps.length > 5 ? 1 : 0, final = now >= budget;
    let corrected = 0;
    for (const { model, end } of run.steps) {
      if (end > now) break;
      context.fillStyle = style.getPropertyValue(`--m${model}`);
      context.fillRect(begin / budget * width, 0, (end - begin) / budget * width - gap + (gap ? 0 : .5), height);
      begin = end;
      if (run.pair && done === batches) corrected += 1;                    // second pass of scheduling by image
      else {
        done += 1;
        correct += net.accuracy[model];
      }
    }
    if (corrected) correct = batches * correctedAccuracy(net.curves[run.pair.join()], corrected / batches);
    const [value, note] = lane.querySelectorAll(".value > *");
    value.textContent = percent(final ? run.accuracy : correct / batches);
    note.textContent = corrected ? `${thousands(corrected * net.batch)} corrected`
      : done === batches && !run.pair ? `ready after ${begin.toFixed(1)} s` : `${thousands(done * net.batch)} answered`;
  });
}

function explain(runs, { net, images, budget }) {
  const [byImage, online, ...single] = runs, best = Math.max(...single.map(run => run.accuracy));
  const used = net.rates.flatMap((rate, i) => online.used[i] ? [`${percent(online.used[i] / online.done, 0)} on slice rate ${rate}`] : []);
  const how = byImage.pair ? `Slice rate ${net.rates[byImage.pair[1]]} answers all images, then slice rate ${net.rates[byImage.pair[0]]} corrects the ${
    percent(byImage.used[byImage.pair[0]] / byImage.done, 0)} least certain ones.` : "For this request, scheduling by image uses the same plan as the scheduler.";
  $("result").replaceChildren(el("b", {}, `${percent(byImage.accuracy)} of ${thousands(images)} images`),
    ` answered correctly within ${budget} s; ${percent(online.accuracy)} with the scheduler, ${percent(best)} with the best single sub-model. ${how}
    The scheduler runs ${used.join(", ") || "nothing in time"}.`);
}

let frame = 0, shown = null;
function play(runs, setting) {
  cancelAnimationFrame(frame);
  shown = { runs, setting };
  $("result").textContent = "";
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches, start = performance.now(), length = still ? 0 : 3500;
  const step = time => {
    const now = length ? Math.min(1, (time - start) / length) * setting.budget : setting.budget;
    drawLanes(runs, setting, now);
    if (now < setting.budget) frame = requestAnimationFrame(step);
    else explain(runs, setting);
  };
  frame = requestAnimationFrame(step);
}

function preview() {
  cancelAnimationFrame(frame);
  const setting = settings(), runs = simulate(setting);
  $("images-text").textContent = thousands(setting.images);
  $("budget-text").textContent = `${setting.budget} s`;
  $("speed-text").textContent = $("speed").value === "100" ? "as measured" : `${$("speed").value} %`;
  shown = { runs, setting };
  drawLanes(runs, setting, setting.budget);
  explain(runs, setting);
}

$("play").addEventListener("click", () => { const setting = settings(); play(simulate(setting), setting); });
$("real").hidden = !live?.can_serve;
$("real").addEventListener("click", async () => {
  const net = data.networks[live.run];
  if (net && $("network").value !== live.run) { $("network").value = live.run; newNetwork(); }
  const setting = settings(), runs = [], methods = ["image", "scheduler", ...setting.net.rates.map(String)];
  $("real").disabled = $("play").disabled = true;
  try {
    for (const method of methods) {
      $("result").textContent = `Serving ${thousands(setting.images)} images on ${live.device}: ${runs.length + 1} of ${methods.length} …`;
      const answer = await ask("api/serve", JSON.stringify({ images: setting.images, budget: setting.budget, method }));
      const used = setting.net.rates.map((_, i) => answer.steps.filter(step => step[0] === i).length);
      runs.push({ ...answer, used, done: answer.done / setting.net.batch, steps: answer.steps.map(([model, end]) => ({ model, end })) });
    }
    play(runs, setting);
  } catch (error) {
    $("result").replaceChildren(el("span", { class: "error" }, error.message));
  } finally {
    $("real").disabled = $("play").disabled = false;
  }
});

// ------------------------------------------------------------------------------------------------ chart over request sizes
const CHART = { width: 860, height: 300, left: 46, right: 12, top: 12, bottom: 40 };
let curves = [];

function drawChart() {
  const { net, budget, slowdown } = settings(), most = net.measured.images.at(-1), points = 90;
  const sizes = Array.from({ length: points }, (_, i) => Math.max(1, Math.round(most / net.batch * (i + 1) / points)));
  curves = sizes.map(batches => ({ images: batches * net.batch, values: simulate({ net, batches, budget, slowdown }).map(run => run.accuracy) }));
  const { width, height, left, right, top, bottom } = CHART, svg = $("chart");
  const x = images => left + images / most * (width - left - right), y = value => top + (1 - value) * (height - top - bottom);
  svg.replaceChildren();
  for (const value of [0, .25, .5, .75, 1]) {
    svg.append(el("line", { x1: left, x2: width - right, y1: y(value), y2: y(value), stroke: value ? "#e4e9f1" : "#98a4b8" }),
      el("text", { x: left - 8, y: y(value) + 4, "text-anchor": "end" }, `${100 * value} %`));
  }
  const step = [1000, 2000, 5000, 10000, 20000].find(size => most / size <= 9);
  for (let images = 0; images <= most; images += step) {
    svg.append(el("text", { x: x(images), y: height - bottom + 18, "text-anchor": "middle" }, thousands(images)));
  }
  svg.append(el("text", { x: (left + width - right) / 2, y: height - 4, "text-anchor": "middle" }, "Images in one request"));
  const order = methodsOf(net).reverse();                                  // the schedulers are drawn last
  for (const k of order) {
    const path = curves.map(({ images, values }, i) => `${i ? "L" : "M"}${x(images).toFixed(1)},${y(values[k]).toFixed(1)}`).join("");
    svg.append(el("path", { d: path, fill: "none", stroke: colorOf(k), "stroke-width": k < S ? 3 : 2, "stroke-linejoin": "round" }));
  }
  if (budget === net.budget && slowdown === 1) {
    const measured = net.measured.accuracy;
    for (const k of order) {
      net.measured.images.forEach((images, i) => svg.append(el("circle", { cx: x(images), cy: y(measured[k][i]), r: k < S ? 4 : 3,
        fill: colorOf(k), stroke: "#fff", "stroke-width": 1.2 })));
    }
  }
  svg.append(el("line", { id: "cursor", y1: top, y2: height - bottom, stroke: "#55637c", "stroke-dasharray": "3 3", visibility: "hidden" }));
  $("measured-note").hidden = !(budget === net.budget && slowdown === 1);
  $("legend").replaceChildren(...methodsOf(net).map(k => el("span", {},
    el("i", { class: "dot", style: `--color:${colorOf(k)}` }), nameOf(net, k))));
  const head = el("tr", {}, el("th", {}, "Images"), ...methodsOf(net).map(k => el("th", {}, nameOf(net, k))));
  $("table").replaceChildren(el("caption", {}, "Measured on the GPU, time budget 8 s"), head, ...net.measured.images.map((images, i) => el("tr", {},
    el("td", {}, thousands(images)), ...net.measured.accuracy.map(values => el("td", {}, percent(values[i]))))));
}

$("chart").addEventListener("pointermove", event => {
  const box = $("chart").getBoundingClientRect(), { width, left, right } = CHART, net = network();
  const position = ((event.clientX - box.left) / box.width * width - left) / (width - left - right);
  const index = Math.min(curves.length - 1, Math.max(0, Math.round(position * curves.length) - 1)), { images, values } = curves[index];
  const place = left + images / net.measured.images.at(-1) * (width - left - right);
  $("cursor").setAttribute("x1", place);
  $("cursor").setAttribute("x2", place);
  $("cursor").setAttribute("visibility", "visible");
  $("tip").replaceChildren(el("b", {}, `${thousands(images)} images`), ...values.map((value, k) => el("div", {},
    el("i", { class: "dot", style: `--color:${colorOf(k)}` }), nameOf(net, k), el("b", {}, percent(value)))));
  $("tip").hidden = false;
  const pixels = place / width * box.width, size = $("tip").offsetWidth;
  $("tip").style.left = `${pixels + size + 24 > box.width ? pixels - size - 14 : pixels + 14}px`;
});
$("chart").addEventListener("pointerleave", () => { $("tip").hidden = true; $("cursor").setAttribute("visibility", "hidden"); });

function newNetwork() {
  buildLanes(network());
  preview();
  drawChart();
}
$("images").addEventListener("input", preview);
for (const id of ["budget", "speed"]) $(id).addEventListener("input", () => { preview(); drawChart(); });
$("network").addEventListener("change", newNetwork);
addEventListener("resize", () => shown && drawLanes(shown.runs, shown.setting, shown.setting.budget));
newNetwork();
document.documentElement.dataset.ready = "true";
