// Replays games recorded from the Python simulation and requires the JavaScript engine to give
// the same positions, step by step. Run after `python web/hunt/build.py --check`.
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const E = require("../engine.js");
const fixturePath = process.env.HUNT_FIXTURE || path.join(__dirname, "..", "dist", "fixture.json");
const fixture = JSON.parse(fs.readFileSync(fixturePath, "utf8"));

// Both engines use IEEE doubles, but Math.tanh, Math.cos and numpy's versions can differ in the
// last bit. A game is chaotic enough (a hider just misses a wall corner) that such a difference
// is amplified roughly exponentially once a trained brain is chasing or fleeing (a difference of
// 1e-13 grows past 1e-3 within about 250 steps). So the test has two parts: every recorded game
// agrees to 1e-6 for the first 90 steps, and on fresh JavaScript arenas the final brains score
// what the Python evaluation says they score.
const EARLY = 90;
const TOL = 1e-6;

function replay(c) {
  let earlyWorst = 0;
  let exact = 0;
  let outcomes = 0;
  c.layouts.forEach((layout, g) => {
    const hunters = c.hunters ? E.neuralPolicy(Float64Array.from(c.hunters)) : E.chaserPolicy;
    const hiders = c.hiders ? E.neuralPolicy(Float64Array.from(c.hiders)) : E.runnerPolicy;
    const world = E.createWorld(layout);
    let gameWorst = 0;
    for (let t = 0; t < E.C.STEPS; t++) {
      E.tick(world, hunters, hiders, null);
      let drift = 0;
      for (let a = 0; a < 4; a++) {
        for (let k = 0; k < 2; k++) {
          drift = Math.max(drift, Math.abs(world.xy[a][k] - c.positions[g][t][a][k]));
        }
      }
      if (t < EARLY) earlyWorst = Math.max(earlyWorst, drift);
      gameWorst = Math.max(gameWorst, drift);
    }
    if (gameWorst < TOL) exact += 1;
    if (world.survival[0] === c.survival[g][0] && world.survival[1] === c.survival[g][1]) {
      outcomes += 1;
    }
  });
  return { earlyWorst, exact, outcomes, games: c.layouts.length };
}

for (const name of Object.keys(fixture).filter((k) => k !== "expected_survival")) {
  test(`JavaScript replays the Python games: ${name}`, () => {
    const r = replay(fixture[name]);
    assert.ok(r.earlyWorst < TOL, `largest difference in the first ${EARLY} steps: ${r.earlyWorst}`);
    if (fixture[name].hunters === null && fixture[name].hiders === null) {
      assert.equal(r.exact, r.games, "hand-written players must agree for all 360 steps");
    }
  });
}

test("final brains score in JavaScript what the Python evaluation says they score", () => {
  const c = fixture.brains;
  const expected = fixture.expected_survival;
  const random = E.rng(12345);
  const games = 150;
  let total = 0;
  for (let g = 0; g < games; g++) {
    const world = E.createWorld(E.makeLayout(random));
    const hunters = E.neuralPolicy(Float64Array.from(c.hunters));
    const hiders = E.neuralPolicy(Float64Array.from(c.hiders));
    for (let t = 0; t < E.C.STEPS && E.hidersLeft(world); t++) E.tick(world, hunters, hiders, null);
    total += (world.survival[0] + world.survival[1]) / 2 / E.C.STEPS;
  }
  const mean = total / games;
  assert.ok(Math.abs(mean - expected) < 0.08, `JavaScript ${mean.toFixed(3)} v Python ${expected.toFixed(3)}`);
});
