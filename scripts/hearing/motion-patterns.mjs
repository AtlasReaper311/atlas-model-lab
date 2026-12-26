// Render short drum patterns with the Atlas Motion synth, at tempos and rhythms the network
// was never trained on or tuned against, and log the true hit times.
//
//   node scripts/hearing/motion-patterns.mjs /path/to/atlas-motion /tmp/patterns
//
// Writes <outdir>/NN.wav and <outdir>/NN.json (the true hits, same format as data/hearing/).
import {mkdirSync, writeFileSync} from "node:fs";
import {resolve} from "node:path";
import {pathToFileURL} from "node:url";

const [motionRoot, outDir] = process.argv.slice(2);
if (!motionRoot || !outDir) throw new Error("usage: motion-patterns.mjs <atlas-motion path> <out dir>");
const {Mix} = await import(pathToFileURL(resolve(motionRoot, "scripts/audio/synth.mjs")).href);
mkdirSync(outDir, {recursive: true});

const BASE = 100; // seeds start here so these tracks differ from every other test
for (let n = 0; n < 8; n++) {
  const seconds = 24, m = new Mix(seconds, BASE + n), r = () => m.rnd();
  const bpm = 84 + Math.floor(66 * r()), beat = 60 / bpm, step = beat / 4;
  const kickSteps = [[0, 4, 8, 12], [0, 6, 8, 14], [0, 3, 8, 10], [0, 8]][Math.floor(4 * r())];
  const backbeat = r() < 0.8, sixteenths = r() < 0.5, openHats = r() < 0.5, withBass = r() < 0.7, withPluck = r() < 0.7;
  const root = 28 + Math.floor(8 * r()), scale = [0, 3, 5, 7, 10, 12];
  const hits = [];
  const log = (t, drum) => hits.push({t: +t.toFixed(4), drum});
  m.pad(0, seconds - 0.5, [root + 24, root + 27, root + 31], 0.5 + 0.4 * r(), 0.8, 1500, 1.5);
  for (let s = 0; s * step < seconds - 1; s++) {
    const t = 0.3 + s * step, pos = s % 16;
    if (kickSteps.includes(pos)) { m.kick(t, 0.7 + 0.3 * r(), 45 + 15 * r()); log(t, "kick"); }
    if (backbeat && (pos === 4 || pos === 12)) { m.clap(t, 0.5 + 0.4 * r(), 0.1); log(t, "snare"); }
    if (sixteenths || pos % 2 === 0) {
      const open = openHats && pos % 4 === 2;
      m.hat(t, 0.25 + 0.5 * r(), open, 0.3); log(t, "hat");
    }
    if (withBass && pos % 2 === 0) m.bass(t, root + scale[Math.floor(3 * r())], step * 1.8, 0.6 + 0.3 * r());
    if (withPluck && pos % 2 === 1 && r() < 0.8) m.pluck(t, root + 24 + scale[Math.floor(6 * r())], 0.5 + 0.4 * r(), 0, 0.2);
  }
  const name = String(n).padStart(2, "0");
  m.render(resolve(outDir, `${name}.wav`), {reverbMix: 0.3 + 0.3 * r()});
  hits.sort((a, b) => a.t - b.t);
  writeFileSync(resolve(outDir, `${name}.json`), JSON.stringify({schema: "atlas-model-lab/hits/v1", bpm, hits}));
}
console.log(`wrote 8 patterns to ${outDir}`);
