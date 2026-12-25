// Render one-shot test sounds with the Atlas Motion synth, which is a different
// maker from the Python one the network trained on. Each file holds one sound, 0.14 s in.
// The Motion code lives in the atlas-motion repository (feat/nn-film-v2 and later).
//
//   node scripts/hearing/motion-oneshots.mjs /path/to/atlas-motion /tmp/oneshots
//
// Writes <outdir>/NNN-<label>.wav and <outdir>/labels.json.
import {mkdirSync, writeFileSync} from "node:fs";
import {resolve} from "node:path";
import {pathToFileURL} from "node:url";

const [motionRoot, outDir] = process.argv.slice(2);
if (!motionRoot || !outDir) throw new Error("usage: motion-oneshots.mjs <atlas-motion path> <out dir>");
const {Mix} = await import(pathToFileURL(resolve(motionRoot, "scripts/audio/synth.mjs")).href);
mkdirSync(outDir, {recursive: true});

const make = {
  kick: (m, r) => m.kick(0.14, 0.5 + 0.5 * r(), 42 + 28 * r(), false),
  snare: (m, r) => m.clap(0.14, 0.5 + 0.5 * r(), -0.5 + r()),
  hat: (m, r) => m.hat(0.14, 0.4 + 0.6 * r(), r() < 0.35, -0.5 + r()),
  pluck: (m, r) => m.pluck(0.14, 48 + Math.floor(36 * r()), 0.6 + 0.4 * r(), 0, 0.2 + 0.3 * r()),
  bass: (m, r) => m.bass(0.14, 28 + Math.floor(16 * r()), 0.2 + 0.2 * r(), 0.7 + 0.3 * r()),
  bell: (m, r) => m.bell(0.14, 60 + Math.floor(30 * r()), 0.6 + 0.4 * r(), 0, 1.5),
};
const labels = [];
let id = 0;
for (const [name, count] of [["kick", 100], ["snare", 100], ["hat", 100], ["pluck", 30], ["bass", 30], ["bell", 30]]) {
  for (let i = 0; i < count; i++) {
    const m = new Mix(1.6, 5000 + id), r = () => m.rnd();
    make[name](m, r);
    const file = `${String(id).padStart(3, "0")}-${name}.wav`;
    m.render(resolve(outDir, file), {reverbMix: 0.1 + 0.4 * r()});
    labels.push({file, drums: ["kick", "snare", "hat"].includes(name) ? [name] : [], source: name});
    id++;
  }
}
writeFileSync(resolve(outDir, "labels.json"), JSON.stringify(labels));
console.log(`wrote ${labels.length} sounds to ${outDir}`);
