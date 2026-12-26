// Proves the browser engine matches the NumPy model: logits and attention agree to float16 noise.
// Usage: node web/tiny-gpt/check_engine.mjs   (needs index.html built by build.py)
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const E = require("./engine.js");
const here = new URL(".", import.meta.url).pathname;
const vectors = JSON.parse(readFileSync(here + "check-vectors.json", "utf8"));
const html = readFileSync(here + "index.html", "utf8");
const start = html.indexOf("const DATA = ") + "const DATA = ".length;
const end = html.indexOf(";\n(function () {", start);
const data = JSON.parse(html.slice(start, end));
const ids = Array.from(vectors.prompt, (c) => data.vocab.indexOf(c));
let worst = 0;
for (const v of vectors.vectors) {
  const ck = data.checkpoints.find((c) => c.step === v.step);
  const params = E.unpack(data.config, E.decodeFloat16Base64(ck.w));
  const { logits, attention } = E.forward(data.config, params, ids);
  const lastLayer = attention[attention.length - 1][0];
  for (let i = 0; i < logits.length; i += 1) worst = Math.max(worst, Math.abs(logits[i] - v.logits[i]));
  for (let i = 0; i < lastLayer.length; i += 1) {
    worst = Math.max(worst, Math.abs(lastLayer[i] - v.attention_last_layer_head0[i]));
  }
}
console.log("largest difference between JavaScript and NumPy:", worst.toExponential(2));
if (!(worst < 2e-3)) { console.error("engine does not match the NumPy model"); process.exit(1); }
