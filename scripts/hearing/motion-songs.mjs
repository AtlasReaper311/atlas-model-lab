// Render busy, hard test songs with the Atlas Motion synth and log the true drum hits.
// Quiet hats, sixteenth-note synth lines, a bass line, a loud pad, risers and sidechain
// pumping all play at once: the cases the first network got wrong.
//
//   node scripts/hearing/motion-songs.mjs /path/to/atlas-motion /tmp/songs 300 6
//
// Arguments: atlas-motion path, output folder, first seed, number of songs.
// Writes NN.wav and NN.json (true hits, same format as data/hearing/).
import {mkdirSync, writeFileSync} from "node:fs";
import {resolve} from "node:path";
import {pathToFileURL} from "node:url";

const [motionRoot, outDir, firstSeed, count] = process.argv.slice(2);
if (!motionRoot || !outDir || !firstSeed || !count) throw new Error("usage: motion-songs.mjs <atlas-motion> <out dir> <first seed> <count>");
const {Mix} = await import(pathToFileURL(resolve(motionRoot, "scripts/audio/synth.mjs")).href);
mkdirSync(outDir, {recursive: true});

for (let n = 0; n < Number(count); n++) {
  const seconds = 30, m = new Mix(seconds, Number(firstSeed) + n), r = () => m.rnd();
  const bpm = 78 + Math.floor(84 * r()), beat = 60 / bpm, step = beat / 4;
  const kicks = [[0, 4, 8, 12], [0, 6, 8, 14], [0, 3, 8, 10, 14], [0, 8], [0, 4, 8, 11]][Math.floor(5 * r())];
  const backbeat = r() < 0.85, hatMode = Math.floor(3 * r()); // 0: 8ths, 1: 16ths, 2: offbeats only
  const hatLevel = 0.1 + 0.4 * r(), openHats = r() < 0.5, ghost = r() < 0.4;
  const root = 26 + Math.floor(10 * r()), scale = [0, 2, 3, 5, 7, 8, 10, 12];
  const padLevel = 0.6 + 0.8 * r(), arpLevel = 0.5 + 0.5 * r(), arpEvery = r() < 0.5 ? 1 : 2;
  const hits = [];
  const log = (t, drum) => hits.push({t: +t.toFixed(4), drum});
  m.pad(0, seconds - 0.5, [root + 24, root + 27, root + 31, root + 34], padLevel, 0.9, 2200, 0.8);
  for (let s = 0; s * step < seconds - 1.2; s++) {
    const t = 0.3 + s * step, pos = s % 16, bar = Math.floor(s / 16);
    if (kicks.includes(pos) && !(bar % 8 === 7 && pos > 8)) { m.kick(t, 0.6 + 0.4 * r(), 44 + 16 * r()); log(t, "kick"); }
    if (ghost && pos === 15 && r() < 0.5) { m.kick(t, 0.35, 50); log(t, "kick"); }
    if (backbeat && (pos === 4 || pos === 12)) { m.clap(t, 0.4 + 0.5 * r(), 0.1); log(t, "snare"); }
    const hat = hatMode === 1 || (hatMode === 0 && pos % 2 === 0) || (hatMode === 2 && pos % 4 === 2);
    if (hat) { m.hat(t, hatLevel * (0.5 + r()), openHats && pos % 8 === 6, 0.3); log(t, "hat"); }
    if (pos % 2 === 0) m.bass(t, root + scale[Math.floor(4 * r())], step * 1.8, 0.7 + 0.3 * r());
    if (s % arpEvery === 0 && r() < 0.9) m.pluck(t, root + 24 + scale[Math.floor(8 * r())], arpLevel * (0.6 + 0.4 * r()), 0, 0.2);
    if (pos === 0 && bar % 4 === 3) m.noise(t - beat * 3, t, 400, 5000, 0.5 + 0.4 * r());
    if (pos === 0 && bar % 4 === 0 && r() < 0.5) m.bell(t, root + 36 + scale[Math.floor(8 * r())], 0.5, 0, 1.5);
  }
  const name = String(n).padStart(2, "0");
  m.render(resolve(outDir, `${name}.wav`), {reverbMix: 0.3 + 0.35 * r()});
  hits.sort((a, b) => a.t - b.t);
  writeFileSync(resolve(outDir, `${name}.json`), JSON.stringify({schema: "atlas-model-lab/hits/v1", bpm, hits}));
}
console.log(`wrote ${count} songs to ${outDir}`);
