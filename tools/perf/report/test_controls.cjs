// Run the actual event handlers with small DOM stand-ins, without a renderer or dependencies.
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const test = require("node:test");
const assert = require("node:assert/strict");
const app = {queueMicrotask};
vm.runInNewContext(fs.readFileSync(path.join(__dirname, "report.js"), "utf8"), app);

function node(data = {}, children = {}) {
  const listeners = {};
  return {
    dataset: data, children, textContent: "", style: {setProperty(k, v) { this[k] = v; }},
    querySelector(selector) { return this.children[selector]; },
    querySelectorAll(selector) { return this.children[selector] || []; },
    classList: {add(name) { this[name] = true; }},
    setAttribute(k, v) { this[k] = v; },
    addEventListener(name, fn) { listeners[name] = fn; },
    fire(name, event) { listeners[name](event); }
  };
}

test("typed input is literal and filters combine with the selected statistic", () => {
  const a = node({stat: "value", kind: "better"});
  const b = node({stat: "p95", kind: "worse"});
  const c = node({stat: "value", kind: "unpaired"});
  const first = node({device: "Intel"}, {".case": {textContent: "Zoom [all]"}, ".result": [a, b]});
  const second = node({device: "Other"}, {".case": {textContent: "Zoom"}, ".result": [c]});
  const group = node({}, {".ruler": [node({stat: "value"}), node({stat: "p95"})], ".row": [first, second]});
  const controls = ["stat", "search", "device", "kind"].map(filter => node({filter}));
  const [stat, search, device, kind] = controls;
  const form = node({}, {"[data-filter]": controls, '[data-filter="stat"]': stat});
  const matched = node();
  const chart = node({initial: "value"}, {form, ".study": [group], ".matched": matched});
  app.initChart(chart);
  assert.equal(stat.value, "value");
  assert.equal(b.hidden, true);
  assert.equal(matched.textContent, "2 of 2 rows");
  device.value = "Intel";
  search.value = " [ALL] ";
  form.fire("input");
  assert.equal(matched.textContent, "1 of 2 rows");
  assert.equal(second.hidden, true);
  kind.value = "worse";
  form.fire("input");
  assert.match(matched.textContent, /No matching rows/);
  assert.equal(group.hidden, true);
  stat.value = "p95";
  form.fire("input");
  assert.equal(group.hidden, false);
  assert.equal(first.hidden, false);
  assert.equal(b.hidden, false);
  assert.equal(a.hidden, true);
  stat.value = "both";
  form.fire("input");
  assert.equal(a.hidden, false);
  assert.equal(b.hidden, false);
  assert.equal(app.selected("neutral", "paired"), true);
  assert.equal(app.selected("unpaired", "paired"), false);
});

function plate(widths) {
  const range = node();
  const positions = [0, 50, 100].map(split => node({split}));
  const stage = node();
  stage.getBoundingClientRect = () => ({left: 25, width: 200});
  stage.setPointerCapture = id => { stage.pointer = id; };
  stage.hasPointerCapture = id => stage.pointer === id;
  const caption = node();
  const split = node();
  split.hidden = true;
  const figure = node({}, {
    ".captures": stage, ".dimensions": caption, ".split": split, '[type="range"]': range,
    'input[type="range"]': range, "[data-split]": positions,
    img: widths.map(naturalWidth => ({naturalWidth, naturalHeight: 100, complete: true}))
  });
  app.initPlate(figure);
  return {range, positions, stage, figure, split, caption};
}

test("native range, step controls and pointer gestures expose the same value", () => {
  const {range, positions, stage, figure, split} = plate([400, 400]);
  assert.equal(split.hidden, false);
  assert.equal(stage.classList.aligned, true);
  assert.equal(range["aria-valuetext"], "50% before, 50% after");
  range.valueAsNumber = 49;
  range.fire("input");
  assert.equal(figure.style["--before"], "49%");
  assert.equal(range["aria-valuetext"], "49% before, 51% after");
  for (const position of positions) {
    position.fire("click");
    assert.equal(range.value, String(position.dataset.split));
  }
  stage.fire("pointerdown", {button: 0, isPrimary: true, pointerId: 5, clientX: 75});
  assert.equal(range.value, "25");
  stage.fire("pointermove", {pointerId: 5, clientX: 600});
  assert.equal(range.value, "100");
  assert.equal(figure.dataset.edge, "yes");
});

test("unmatched, single and broken captures never present an aligned slider", () => {
  for (const widths of [[300, 400], [400], [400, 0]]) {
    const {stage, split, caption} = plate(widths);
    assert.equal(split.hidden, true);
    assert.equal(stage.classList.aligned, undefined);
    assert.ok(caption.textContent);
  }
});
