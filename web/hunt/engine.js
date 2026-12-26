// Hunters and hiders: the game and the brains, in plain JavaScript.
//
// This file repeats the arithmetic of src/atlas_model_lab/hunt (arena.py, brain.py, sim.py and
// policies.py) line for line. web/hunt/test/engine.test.cjs replays games recorded from the
// Python code and requires the same positions, step by step.
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.HuntEngine = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const C = {
    BODY_RADIUS: 0.025,
    SENSE_RADIUS: 0.05,
    TAG_DISTANCE: 0.05,
    N_RAYS: 17,
    FOV: (300 * Math.PI) / 180,
    VIEW_RANGE: 0.7,
    HUNTER_SPEED: 0.0115,
    HIDER_SPEED: 0.0135,
    TURN_MAX: 0.3,
    STEPS: 360,
    N_WALLS: 5,
    N_HUNTERS: 2,
    N_HIDERS: 2,
    N_AGENTS: 4,
    HIDDEN: 16,
  };
  C.OBS_SIZE = 3 * C.N_RAYS + 1;
  C.PARAMS =
    C.OBS_SIZE * C.HIDDEN + C.HIDDEN * C.HIDDEN + C.HIDDEN + C.HIDDEN * 2 + 2;
  const TINY = 1e-9;
  const OFFSETS = [];
  for (let r = 0; r < C.N_RAYS; r++) {
    OFFSETS.push(-C.FOV / 2 + (C.FOV * r) / (C.N_RAYS - 1));
  }
  const team = (i) => (i < C.N_HUNTERS ? 0 : 1);

  function safe(v) {
    return Math.abs(v) < TINY ? TINY : v;
  }

  // ---- brains -------------------------------------------------------------------------------
  function unpack(vector) {
    let o = 0;
    const take = (n) => {
      const a = vector.subarray ? vector.subarray(o, o + n) : vector.slice(o, o + n);
      o += n;
      return a;
    };
    return {
      wx: take(C.OBS_SIZE * C.HIDDEN),
      wh: take(C.HIDDEN * C.HIDDEN),
      b: take(C.HIDDEN),
      wo: take(C.HIDDEN * 2),
      bo: take(2),
    };
  }

  // One step for one body. Returns { turn, thrust } and replaces `hidden` in place.
  function think(w, obs, hidden) {
    const H = C.HIDDEN;
    const next = new Float64Array(H);
    for (let j = 0; j < H; j++) {
      let s = 0;
      for (let i = 0; i < C.OBS_SIZE; i++) s += obs[i] * w.wx[i * H + j];
      for (let i = 0; i < H; i++) s += hidden[i] * w.wh[i * H + j];
      next[j] = Math.tanh(s + w.b[j]);
    }
    hidden.set(next);
    let t = 0;
    let p = 0;
    for (let i = 0; i < H; i++) {
      t += next[i] * w.wo[i * 2];
      p += next[i] * w.wo[i * 2 + 1];
    }
    return { turn: Math.tanh(t + w.bo[0]), thrust: (Math.tanh(p + w.bo[1]) + 1) / 2 };
  }

  // ---- the world ----------------------------------------------------------------------------
  function createWorld(layout) {
    const world = {
      walls: layout.walls.map((w) => w.slice()),
      xy: layout.xy.map((p) => p.slice()),
      heading: layout.heading.slice(),
      alive: [true, true, true, true],
      bump: [0, 0, 0, 0],
      obs: [],
      survival: [C.STEPS, C.STEPS],
      t: 0,
      caughtAt: [-1, -1],
    };
    world.obs = sense(world);
    return world;
  }

  function sense(world) {
    const out = [];
    for (let a = 0; a < C.N_AGENTS; a++) {
      const ox = world.xy[a][0];
      const oy = world.xy[a][1];
      const wall = new Array(C.N_RAYS);
      const enemy = new Array(C.N_RAYS);
      const ally = new Array(C.N_RAYS);
      for (let r = 0; r < C.N_RAYS; r++) {
        const ang = world.heading[a] + OFFSETS[r];
        const dx = safe(Math.cos(ang));
        const dy = safe(Math.sin(ang));
        let wt = Math.min(
          dx > 0 ? (1 - ox) / dx : (0 - ox) / dx,
          dy > 0 ? (1 - oy) / dy : (0 - oy) / dy
        );
        for (const [x0, y0, x1, y1] of world.walls) {
          const txa = (x0 - ox) / dx;
          const txb = (x1 - ox) / dx;
          const tya = (y0 - oy) / dy;
          const tyb = (y1 - oy) / dy;
          const near = Math.max(Math.min(txa, txb), Math.min(tya, tyb));
          const far = Math.min(Math.max(txa, txb), Math.max(tya, tyb));
          if (near <= far && far > 0) wt = Math.min(wt, Math.max(near, 0));
        }
        wt = Math.min(wt, C.VIEW_RANGE);
        let et = Infinity;
        let at = Infinity;
        const s2 = C.SENSE_RADIUS * C.SENSE_RADIUS;
        for (let j = 0; j < C.N_AGENTS; j++) {
          if (j === a || !world.alive[j]) continue;
          const cx = world.xy[j][0] - ox;
          const cy = world.xy[j][1] - oy;
          const along = cx * dx + cy * dy;
          const miss2 = cx * cx + cy * cy - along * along;
          if (!(miss2 < s2) || !(along > 0)) continue;
          const reach = along - Math.sqrt(s2 - miss2);
          if (!(reach < wt)) continue;
          if (team(j) !== team(a)) et = Math.min(et, reach);
          else at = Math.min(at, reach);
        }
        wall[r] = 1 - wt / C.VIEW_RANGE;
        enemy[r] = isFinite(et) ? 1 - et / C.VIEW_RANGE : 0;
        ally[r] = isFinite(at) ? 1 - at / C.VIEW_RANGE : 0;
      }
      out.push(Float64Array.from([...wall, ...enemy, ...ally, world.bump[a]]));
    }
    return out;
  }

  function pushOut(world) {
    const touched = [false, false, false, false];
    const r = C.BODY_RADIUS;
    for (let pass = 0; pass < 2; pass++) {
      for (const [x0, y0, x1, y1] of world.walls) {
        for (let a = 0; a < C.N_AGENTS; a++) {
          const px = world.xy[a][0];
          const py = world.xy[a][1];
          const qx = Math.min(Math.max(px, x0), x1);
          const qy = Math.min(Math.max(py, y0), y1);
          const dx = px - qx;
          const dy = py - qy;
          const dist = Math.sqrt(dx * dx + dy * dy);
          if (!(dist < r)) continue;
          touched[a] = true;
          if (dx === 0 && dy === 0) {
            const left = px - x0;
            const right = x1 - px;
            const down = py - y0;
            const up = y1 - py;
            const best = Math.min(Math.min(left, right), Math.min(down, up));
            if (left === best) world.xy[a][0] = x0 - r;
            else if (right === best) world.xy[a][0] = x1 + r;
            else world.xy[a][1] = down === best ? y0 - r : y1 + r;
          } else {
            const scale = (r - dist) / dist;
            world.xy[a][0] = px + dx * scale;
            world.xy[a][1] = py + dy * scale;
          }
        }
      }
    }
    for (let a = 0; a < C.N_AGENTS; a++) {
      for (let k = 0; k < 2; k++) {
        const c = Math.min(Math.max(world.xy[a][k], r), 1 - r);
        if (c !== world.xy[a][k]) touched[a] = true;
        world.xy[a][k] = c;
      }
    }
    return touched;
  }

  // actions[i] = { turn: -1..1, thrust: 0..1 } for every agent.
  function advance(world, actions) {
    const live = world.alive.slice();
    for (let a = 0; a < C.N_AGENTS; a++) {
      if (!live[a]) continue;
      const turn = Math.min(Math.max(actions[a].turn, -1), 1);
      const thrust = Math.min(Math.max(actions[a].thrust, 0), 1);
      world.heading[a] += turn * C.TURN_MAX;
      const speed = (a < C.N_HUNTERS ? C.HUNTER_SPEED : C.HIDER_SPEED) * thrust;
      world.xy[a][0] += Math.cos(world.heading[a]) * speed;
      world.xy[a][1] += Math.sin(world.heading[a]) * speed;
    }
    const touched = pushOut(world);
    for (let a = 0; a < C.N_AGENTS; a++) world.bump[a] = touched[a] ? 1 : 0;
    world.t += 1;
    const events = [];
    for (let h = C.N_HUNTERS; h < C.N_AGENTS; h++) {
      if (!world.alive[h]) continue;
      for (let u = 0; u < C.N_HUNTERS; u++) {
        const dx = world.xy[u][0] - world.xy[h][0];
        const dy = world.xy[u][1] - world.xy[h][1];
        if (Math.sqrt(dx * dx + dy * dy) < C.TAG_DISTANCE) {
          world.alive[h] = false;
          world.survival[h - C.N_HUNTERS] = world.t;
          world.caughtAt[h - C.N_HUNTERS] = world.t;
          events.push({ hider: h, hunter: u });
          break;
        }
      }
    }
    world.obs = sense(world);
    return events;
  }

  function hidersLeft(world) {
    return world.alive[2] || world.alive[3];
  }

  // ---- policies -----------------------------------------------------------------------------
  const wrap = (a) => ((((a + Math.PI) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)) - Math.PI;

  // A team policy returns actions for its two bodies: (world, teamIndex) -> [{turn, thrust} x2].
  function neuralPolicy(vector) {
    const w = unpack(vector);
    const hidden = [new Float64Array(C.HIDDEN), new Float64Array(C.HIDDEN)];
    return {
      name: 'brain',
      act(world, t) {
        const lo = t === 0 ? 0 : C.N_HUNTERS;
        return [0, 1].map((i) => think(w, world.obs[lo + i], hidden[i]));
      },
    };
  }

  function nearestVector(world, from, targets, needAlive) {
    let best = null;
    let bestD = Infinity;
    for (const j of targets) {
      if (needAlive && !world.alive[j]) continue;
      const dx = world.xy[j][0] - world.xy[from][0];
      const dy = world.xy[j][1] - world.xy[from][1];
      const d = Math.sqrt(dx * dx + dy * dy);
      if (d < bestD) {
        bestD = d;
        best = [dx, dy];
      }
    }
    return best || [0, 0];
  }

  const chaserPolicy = {
    name: 'chaser',
    act(world) {
      const anyone = hidersLeft(world);
      return [0, 1].map((i) => {
        const g = nearestVector(world, i, [2, 3], true);
        const want = Math.atan2(g[1], g[0]);
        const turn = Math.min(Math.max(wrap(want - world.heading[i]) / C.TURN_MAX, -1), 1);
        return { turn, thrust: anyone ? 1 : 0 };
      });
    },
  };

  const runnerPolicy = {
    name: 'runner',
    act(world) {
      return [2, 3].map((a) => {
        const gv = nearestVector(world, a, [0, 1], false);
        const n = Math.max(Math.sqrt(gv[0] * gv[0] + gv[1] * gv[1]), 1e-9);
        let sx = -gv[0] / n;
        let sy = -gv[1] / n;
        const px = world.xy[a][0];
        const py = world.xy[a][1];
        sx += ((Math.max(0.15 - px, 0) - Math.max(px - 0.85, 0)) / 0.15) * 2;
        sy += ((Math.max(0.15 - py, 0) - Math.max(py - 0.85, 0)) / 0.15) * 2;
        for (const [x0, y0, x1, y1] of world.walls) {
          const qx = Math.min(Math.max(px, x0), x1);
          const qy = Math.min(Math.max(py, y0), y1);
          const dx = px - qx;
          const dy = py - qy;
          const dist = Math.max(Math.sqrt(dx * dx + dy * dy), 1e-9);
          const strength = (Math.max(0.12 - dist, 0) / 0.12) * 2;
          sx += (dx / dist) * strength;
          sy += (dy / dist) * strength;
        }
        const goal = Math.atan2(sy, sx);
        const turn = Math.min(Math.max(wrap(goal - world.heading[a]) / C.TURN_MAX, -1), 1);
        return { turn, thrust: world.alive[a] ? 1 : 0 };
      });
    },
  };

  // Human control: steer toward the stick direction, bounded by the same turn rate and top speed
  // as the brains. `stick` is { x, y } in world axes, each -1..1 (y grows down the screen).
  function humanAction(world, agent, stick) {
    const mag = Math.min(1, Math.sqrt(stick.x * stick.x + stick.y * stick.y));
    if (mag < 0.12) return { turn: 0, thrust: 0 };
    const want = Math.atan2(stick.y, stick.x);
    const turn = Math.min(Math.max(wrap(want - world.heading[agent]) / C.TURN_MAX, -1), 1);
    return { turn, thrust: mag };
  }

  // One full step: ask both team policies, let a human override one body, advance.
  function tick(world, hunters, hiders, human) {
    const a = hunters.act(world, 0);
    const b = hiders.act(world, 1);
    const actions = [a[0], a[1], b[0], b[1]];
    if (human) actions[human.agent] = humanAction(world, human.agent, human.stick);
    return advance(world, actions);
  }

  // ---- layouts ------------------------------------------------------------------------------
  function rng(seed) {
    let s = seed >>> 0;
    return function () {
      s = (s + 0x6d2b79f5) >>> 0;
      let t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function clearOfWalls(p, walls, margin) {
    for (const [x0, y0, x1, y1] of walls) {
      const cx = Math.min(Math.max(p[0], x0), x1);
      const cy = Math.min(Math.max(p[1], y0), y1);
      if ((p[0] - cx) ** 2 + (p[1] - cy) ** 2 < margin * margin) return false;
    }
    return true;
  }

  function makeLayout(random) {
    const u = (a, b) => a + (b - a) * random();
    for (;;) {
      const walls = [];
      while (walls.length < C.N_WALLS) {
        const length = u(0.16, 0.36);
        const cx = u(0.12, 0.88);
        const cy = u(0.12, 0.88);
        const horizontal = random() < 0.5;
        const hx = horizontal ? length / 2 : 0.02;
        const hy = horizontal ? 0.02 : length / 2;
        const c = [cx - hx, cy - hy, cx + hx, cy + hy];
        if (c[0] < 0.04 || c[1] < 0.04 || c[2] > 0.96 || c[3] > 0.96) continue;
        const gap = 0.11;
        const clash = walls.some(
          (w) => c[0] < w[2] + gap && c[2] > w[0] - gap && c[1] < w[3] + gap && c[3] > w[1] - gap
        );
        if (!clash) walls.push(c);
      }
      const side = Math.floor(random() * 4);
      const along = u(0.2, 0.8);
      const base = [
        [0.07, along],
        [0.93, along],
        [along, 0.07],
        [along, 0.93],
      ][side];
      const hunters = [0, 1].map(() => [base[0] + u(-0.05, 0.05), base[1] + u(-0.05, 0.05)]);
      const hiders = [0, 1].map(() => [u(0.08, 0.92), u(0.08, 0.92)]);
      const all = hunters.concat(hiders);
      let ok = all.every((p) => clearOfWalls(p, walls, 0.07));
      ok = ok && hiders.every((h) => Math.hypot(h[0] - base[0], h[1] - base[1]) > 0.5);
      ok = ok && Math.hypot(hiders[0][0] - hiders[1][0], hiders[0][1] - hiders[1][1]) > 0.12;
      if (!ok) continue;
      return {
        walls,
        xy: all,
        heading: all.map(() => u(-Math.PI, Math.PI)),
      };
    }
  }

  return {
    C,
    unpack,
    think,
    createWorld,
    sense,
    advance,
    tick,
    hidersLeft,
    neuralPolicy,
    chaserPolicy,
    runnerPolicy,
    humanAction,
    makeLayout,
    rng,
  };
});
