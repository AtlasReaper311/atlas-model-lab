"use strict";
// Checks the browser engine against frames recorded from the NumPy simulation.
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const engine = require("../engine.js");

const fixture = JSON.parse(fs.readFileSync(path.join(__dirname, "fixture.json"), "utf8"));
const result = engine.danceSong(fixture.hits, fixture.duration, { vector: Float64Array.from(fixture.vector), sizes: fixture.sizes });
const points = engine.POINTS * 2;
let worst = 0, worstFrame = 0;
for (let f = 0; f < fixture.frames.length; f += 1) {
  const expected = fixture.frames[f].flat();
  for (let k = 0; k < points; k += 1) {
    const d = Math.abs(result.frames[f * points + k] - expected[k]);
    if (d > worst) { worst = d; worstFrame = f; }
  }
}
console.log(`frames ${fixture.frames.length}, largest difference ${worst.toExponential(2)} m at frame ${worstFrame}`);
console.log(`strikes js ${result.strikes.length} python ${fixture.strikes.length}`);
assert.ok(worst < 0.02, "the browser creature should follow the NumPy creature closely");
assert.strictEqual(result.strikes.length, fixture.strikes.length);
console.log("engine ok");
