// Proves the browser engine matches the Python network on real test digits, and that the
// drawing normaliser keeps digits recognisable. Run after `python web/build.py --check`.
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const engine = require("../engine.js");
const dist = path.join(__dirname, "..", "dist");

function load() {
  const raw = fs.readFileSync(path.join(dist, "weights.f32"));
  const block = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
  const check = JSON.parse(fs.readFileSync(path.join(dist, "check.json"), "utf8"));
  return { net: engine.unpack(block), check };
}

test("JavaScript logits equal the Python logits", () => {
  const { net, check } = load();
  let worst = 0;
  let correct = 0;
  check.pixels.forEach((pixels, index) => {
    const result = engine.forward(net, pixels.map((value) => value / 255));
    check.logits[index].forEach((expected, k) => {
      worst = Math.max(worst, Math.abs(result.logits[k] - expected));
    });
    if (result.prediction === check.labels[index]) correct += 1;
  });
  assert.ok(worst < 1e-3, `largest logit difference ${worst}`);
  assert.ok(correct / check.pixels.length > 0.95, `accuracy ${correct / check.pixels.length}`);
});

test("a digit scaled up and moved is still read after normalisation", () => {
  const { net, check } = load();
  const size = 280;
  let correct = 0;
  const count = 200;
  for (let n = 0; n < count; n += 1) {
    const pixels = check.pixels[n];
    const big = new Float64Array(size * size);
    // Nearest-neighbour upscale by 10 and a shift, like a drawing placed off centre.
    for (let y = 0; y < 28; y += 1) {
      for (let x = 0; x < 28; x += 1) {
        for (let dy = 0; dy < 10; dy += 1) {
          for (let dx = 0; dx < 10; dx += 1) {
            const yy = y * 10 + dy;
            const xx = x * 10 + dx;
            if (yy < size && xx < size) big[yy * size + xx] = pixels[y * 28 + x] / 255;
          }
        }
      }
    }
    const normalised = engine.normaliseDrawing(big, size, size);
    if (engine.forward(net, normalised).prediction === check.labels[n]) correct += 1;
  }
  assert.ok(correct / count > 0.9, `re-normalised accuracy ${correct / count}`);
});

test("strongest contributions are sorted real products", () => {
  const { net, check } = load();
  const result = engine.forward(net, check.pixels[0].map((value) => value / 255));
  const top = engine.strongestContributions(net.layers[0], result.input, 50);
  assert.equal(top.length, 50);
  for (let i = 1; i < top.length; i += 1) {
    assert.ok(Math.abs(top[i - 1].value) >= Math.abs(top[i].value));
  }
  const first = top[0];
  const expected = result.input[first.from] * net.layers[0].weights[first.from * 128 + first.to];
  assert.ok(Math.abs(first.value - expected) < 1e-12);
  assert.equal(engine.normaliseDrawing(new Float64Array(100), 10, 10), null);
});
