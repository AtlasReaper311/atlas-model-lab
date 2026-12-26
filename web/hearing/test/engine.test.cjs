"use strict";
// Requires web/hearing/test/check.json from `python web/hearing/build.py --check`.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const E = require("../engine.js");

const check = JSON.parse(fs.readFileSync(path.join(__dirname, "check.json"), "utf8"));
const layers = E.unpack(E.decodeBase64Float32(check.weights));

function pcm(base64) {
  const bytes = Buffer.from(base64, "base64");
  const ints = new Int16Array(bytes.buffer, bytes.byteOffset, bytes.length / 2);
  return Float64Array.from(ints, (v) => v / 32768);
}

test("log-mel picture matches Python within 0.001 dB", () => {
  for (const item of check.cases) {
    const grid = E.logMel(pcm(item.pcm16));
    [10, 40, 90].forEach((frame, k) => {
      grid[frame].forEach((value, band) => assert.ok(Math.abs(value - item.grid_sample[k][band]) < 1e-3, `${item.name} frame ${frame} band ${band}`));
    });
  }
});

test("onsets match Python exactly", () => {
  for (const item of check.cases) {
    assert.deepEqual(E.pickOnsets(E.logMel(pcm(item.pcm16))), item.onsets, item.name);
  }
});

test("patches and drum probabilities match Python within 0.001", () => {
  let compared = 0;
  for (const item of check.cases) {
    const grid = E.logMel(pcm(item.pcm16));
    item.onsets.forEach((frame, k) => {
      const patch = E.patchAt(grid, frame);
      if (k < item.patches.length) patch.forEach((v, i) => assert.ok(Math.abs(v - item.patches[k][i]) < 1e-3));
      const out = Array.from(E.trace(layers, patch).pop());
      out.forEach((v, i) => assert.ok(Math.abs(v - item.probabilities[k][i]) < 1e-3, `${item.name} onset ${k}`));
      compared += 1;
    });
  }
  assert.ok(compared >= 12);
});

test("resampling a 48 kHz signal matches Python within 1e-5", () => {
  const item = check.resample, out = E.resample(pcm(item.pcm16), item.rate);
  assert.equal(out.length, item.length);
  item.head.forEach((v, i) => assert.ok(Math.abs(out[i] - v) < 1e-5, `head ${i}`));
  item.middle.forEach((v, i) => assert.ok(Math.abs(out[10000 + i] - v) < 1e-5, `middle ${i}`));
});
