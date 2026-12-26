// Proves the browser engine matches NumPy for the old and new models on the comparison page.
// Usage: node web/tiny-gpt/check_engine_v2.mjs   (needs index-v2.html from build_v2.py)
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const E = require("./engine.js");
const here = new URL(".", import.meta.url).pathname;
const check = JSON.parse(readFileSync(here + "check-vectors-v2.json", "utf8"));
const html = readFileSync(here + "index-v2.html", "utf8");
const start = html.indexOf("const DATA = ") + "const DATA = ".length;
const end = html.indexOf(";\n(function () {", start);
const data = JSON.parse(html.slice(start, end));
let worst = 0;
for (const v of check.vectors) {
  const model = data.models[v.model];
  const ids = Array.from(check.prompt, (c) => model.vocab.indexOf(c));
  const params = E.unpack(model.config, E.decodeFloat16Base64(model.checkpoints[v.ck].w));
  const { logits, attention } = E.forward(model.config, params, ids);
  const last = attention[attention.length - 1][0];
  for (let i = 0; i < logits.length; i += 1) worst = Math.max(worst, Math.abs(logits[i] - v.logits[i]));
  for (let i = 0; i < last.length; i += 1) worst = Math.max(worst, Math.abs(last[i] - v.attention_last_layer_head0[i]));
}
console.log("largest difference between JavaScript and NumPy:", worst.toExponential(2));
if (!(worst < 2e-3)) { console.error("engine does not match the NumPy model"); process.exit(1); }
