"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const messages = [];
const self = { postMessage: (message) => messages.push(message) };
const context = { self, performance, atob };
vm.createContext(context);
vm.runInContext(fs.readFileSync(path.join(__dirname, "../models/zerodcepp_weights.js"), "utf8"), context);
vm.runInContext(fs.readFileSync(path.join(__dirname, "../worker.js"), "utf8"), context);

for (const [w, h] of [[32, 24], [16, 48], [48, 16]]) {
  const rgba = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < rgba.length; i += 4) {
    rgba[i] = 8 + (i % 65);
    rgba[i + 1] = 12 + (i % 49);
    rgba[i + 2] = 16 + (i % 33);
    rgba[i + 3] = 255;
  }
  messages.length = 0;
  self.onmessage({ data: { type: "process", id: 1, rgba, w, h, params: { gamma: 0.5, denoiseH: 0.18, postH: 0.05, adaptivePost: true } } });
  assert.equal(messages[0].type, "inputMetrics");
  assert.equal(messages.at(-1).type, "allDone");
  const results = messages.filter((message) => message.type === "methodDone");
  assert.equal(results.length, 7);
  assert.equal(new Set(results.map((result) => result.key)).size, 7);
  assert.ok(results.some((result) => result.key === "zerodcepp"));
  for (const result of results) {
    assert.equal(result.id, 1);
    assert.equal(result.rgba.length, w * h * 4);
    assert.ok(Object.values(result.metrics).every(Number.isFinite), result.key);
    // Missing width/height in guidedFilter previously yielded black results.
    assert.ok(result.metrics.brightness > 0, result.key);
    assert.ok(result.rgba.some((value, i) => i % 4 !== 3 && value > 0), result.key);
    assert.ok(result.rgba.every((value, i) => i % 4 !== 3 || value === 255), result.key);
  }
  assert.ok(results.find((r) => r.key === "gamma").metrics.brightness > messages[0].metrics.brightness);

  messages.length = 0;
  const data = { type: "synthesize", id: 2, rgba, w, h, seed: 42 };
  self.onmessage({ data });
  const first = messages[0];
  assert.equal(first.type, "synthesized");
  assert.equal(first.id, 2);
  assert.equal(first.rgba.length, rgba.length);
  self.onmessage({ data });
  assert.deepEqual(first.rgba, messages[1].rgba);
}

function runOurs(rgba, w, h, params) {
  messages.length = 0;
  self.onmessage({ data: { type: "process", id: 9, rgba, w, h, params } });
  return {
    inputNoise: messages[0].metrics.noise,
    ours: messages.find((message) => message.key === "ours"),
  };
}

// New-version adaptive post: low-noise inputs ignore the high-noise strength,
// while noisy inputs use it and visibly change when it is disabled.
const lowW = 64;
const lowH = 64;
const lowNoise = new Uint8ClampedArray(lowW * lowH * 4);
for (let y = 0; y < lowH; y++) {
  for (let x = 0; x < lowW; x++) {
    const i = (y * lowW + x) * 4;
    lowNoise[i] = 20 + Math.round((x / lowW) * 40);
    lowNoise[i + 1] = 24 + Math.round((y / lowH) * 40);
    lowNoise[i + 2] = 28 + Math.round(((x + y) / (lowW + lowH)) * 40);
    lowNoise[i + 3] = 255;
  }
}
const lowAuto = runOurs(lowNoise, lowW, lowH, { gamma: 0.5, adaptivePost: true, postH: 0.08 });
const lowOff = runOurs(lowNoise, lowW, lowH, { gamma: 0.5, adaptivePost: false, postH: 0 });
assert.ok(lowAuto.inputNoise < 0.03, `expected low-noise fixture, got ${lowAuto.inputNoise}`);
assert.deepEqual(lowAuto.ours.rgba, lowOff.ours.rgba);

let seed = 123456789;
function rand() {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return seed / 4294967296;
}
const highNoise = new Uint8ClampedArray(lowW * lowH * 4);
for (let i = 0; i < highNoise.length; i += 4) {
  const base = 90;
  highNoise[i] = base + Math.round((rand() - 0.5) * 100);
  highNoise[i + 1] = base + Math.round((rand() - 0.5) * 100);
  highNoise[i + 2] = base + Math.round((rand() - 0.5) * 100);
  highNoise[i + 3] = 255;
}
const highAuto = runOurs(highNoise, lowW, lowH, { gamma: 0.5, adaptivePost: true, postH: 0.05 });
const highOff = runOurs(highNoise, lowW, lowH, { gamma: 0.5, adaptivePost: false, postH: 0 });
assert.ok(highAuto.inputNoise >= 0.03, `expected noisy fixture, got ${highAuto.inputNoise}`);
assert.notDeepEqual(highAuto.ours.rgba, highOff.ours.rgba);

console.log("PASS: seven worker methods produce valid nonblack results; Zero-DCE++, adaptive post and seeded synthesis behave as expected.");
