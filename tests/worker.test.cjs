"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const messages = [];
const self = { postMessage: (message) => messages.push(message) };
vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../worker.js"), "utf8"), { self, performance });

for (const [w, h] of [[32, 24], [16, 48], [48, 16]]) {
  const rgba = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < rgba.length; i += 4) {
    rgba[i] = 8 + (i % 65);
    rgba[i + 1] = 12 + (i % 49);
    rgba[i + 2] = 16 + (i % 33);
    rgba[i + 3] = 255;
  }
  messages.length = 0;
  self.onmessage({ data: { type: "process", id: 1, rgba, w, h, params: { gamma: 0.8, denoiseH: 0.18, postH: 0.02 } } });
  assert.equal(messages[0].type, "inputMetrics");
  assert.equal(messages.at(-1).type, "allDone");
  const results = messages.filter((message) => message.type === "methodDone");
  assert.equal(results.length, 6);
  assert.equal(new Set(results.map((result) => result.key)).size, 6);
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
console.log("PASS: six methods produce valid nonblack results; seeded synthesis is repeatable at landscape, portrait and small sizes.");
