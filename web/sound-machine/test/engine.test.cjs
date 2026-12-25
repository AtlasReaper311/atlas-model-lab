"use strict";
/*
 * Proves the JavaScript engine makes the same drum hits as the Python code.
 * Run `python web/sound-machine/build.py --check` first, then `node web/sound-machine/test/engine.test.cjs`.
 */
const fs = require("fs");
const path = require("path");
const assert = require("assert");
const E = require("../engine.js");

const dir = __dirname;
const check = JSON.parse(fs.readFileSync(path.join(dir, "check.json"), "utf8"));
const raw = fs.readFileSync(path.join(dir, "weights.f32"));
const block = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
const model = E.unpack(block, check.sizes);

let worstFeature = 0, worstAudio = 0;
check.cases.forEach((item, index) => {
  const family = [0, 0, 0];
  family[item.family] = 1;
  const features = E.decode(model, Float64Array.from(item.code), Float64Array.from(family));
  features.forEach((value, i) => { worstFeature = Math.max(worstFeature, Math.abs(value - item.features[i])); });
  const audio = E.render(features, Float64Array.from(item.noise), item.stretch);
  audio.forEach((value, i) => { worstAudio = Math.max(worstAudio, Math.abs(value - item.audio[i])); });
  console.log(`case ${index}: decoded and rendered ${audio.length} samples`);
});
console.log(`largest difference in decoded features: ${worstFeature.toExponential(2)}`);
console.log(`largest difference in audio samples:    ${worstAudio.toExponential(2)}`);
assert(worstFeature < 1e-4, "decoder does not match Python");
assert(worstAudio < 2e-4, "rendered audio does not match Python");

// the file writers
const wav = E.wavBytes(Float64Array.from([0, 0.5, -0.5, 1]), 24);
assert.strictEqual(String.fromCharCode(...wav.slice(0, 4)), "RIFF");
assert.strictEqual(wav.length, 44 + 12);
const view = new DataView(wav.buffer);
assert.strictEqual(view.getUint16(34, true), 24);
assert.strictEqual(E.crc32(new TextEncoder().encode("123456789")), 0xCBF43926);
const zip = E.zipBytes([{ name: "a.wav", data: wav }]);
assert.strictEqual(new DataView(zip.buffer).getUint32(0, true), 0x04034b50);

// the same seed makes the same noise
assert.deepStrictEqual(Array.from(E.makeNoise(7).slice(0, 5)), Array.from(E.makeNoise(7).slice(0, 5)));
console.log("engine test passed");
