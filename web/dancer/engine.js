/*
 * Atlas Model Lab, browser engine for the dancing creature.
 * Plain JavaScript, no dependencies. It repeats src/atlas_model_lab/dance/ for one
 * creature: soft-body physics (position-based dynamics), the ears that turn a list of
 * timed drum hits into numbers, and the brain (Dense/ReLU, Dense/ReLU, Dense/tanh).
 * Given a hit list and a brain it plays the whole song ahead of time and returns every
 * frame, so the page can scrub and replay it. tests: web/dancer/test/engine.test.cjs.
 */
(function (root) {
  "use strict";

  const HEAD = 0, FRONT = 1, BACK = 2, TOP = 3, TAIL = 4, F_KNEE = 5, F_FOOT = 6, B_KNEE = 7, B_FOOT = 8;
  const POINTS = 9, MUSCLES = 6;
  const BODY_LEN = 0.50, HUMP_LEN = 0.33, NECK_LEN = 0.26, TAIL_LEN = 0.25, THIGH_LEN = 0.26, SHIN_LEN = 0.26;
  const MASS = [1.1, 2.6, 2.6, 1.6, 0.5, 0.8, 1.4, 0.8, 1.4];
  const INV_MASS = MASS.map((m) => 1 / m);
  const GRAVITY = 9.8, FLOOR_FRICTION = 0.6, DAMPING = 0.9985, SUBSTEP = 1 / 60, POLICY_EVERY = 2;
  const ITERATIONS = 12, BONE_STIFFNESS = 0.9, MUSCLE_STIFFNESS = 0.9, MUSCLE_RESPONSE = 0.4;
  const STRIKE_SPEED = 0.35;
  const BONES = [
    [FRONT, BACK, BODY_LEN], [FRONT, TOP, HUMP_LEN], [BACK, TOP, HUMP_LEN], [FRONT, HEAD, NECK_LEN],
    [BACK, TAIL, TAIL_LEN], [FRONT, F_KNEE, THIGH_LEN], [F_KNEE, F_FOOT, SHIN_LEN],
    [BACK, B_KNEE, THIGH_LEN], [B_KNEE, B_FOOT, SHIN_LEN],
  ];
  const MUSCLE_SPECS = [
    [BACK, F_KNEE, BODY_LEN, THIGH_LEN, 0.9, 2.4], [FRONT, F_FOOT, THIGH_LEN, SHIN_LEN, 0.05, 1.7],
    [FRONT, B_KNEE, BODY_LEN, THIGH_LEN, 0.9, 2.4], [BACK, B_FOOT, THIGH_LEN, SHIN_LEN, 0.05, 1.7],
    [TOP, HEAD, HUMP_LEN, NECK_LEN, 0.4, 2.3], [TOP, TAIL, HUMP_LEN, TAIL_LEN, 0.4, 2.3],
  ];
  const REST_ACTIVATION = [0.45, 0.3, 0.45, 0.3, 0.5, 0.5];

  function muscleLength(activation) {
    return MUSCLE_SPECS.map(([, , l1, l2, low, high], i) => {
      const a = Math.min(1, Math.max(0, activation[i]));
      const angle = low + (high - low) * a;
      return Math.sqrt(l1 * l1 + l2 * l2 + 2 * l1 * l2 * Math.cos(angle));
    });
  }

  function restPose() {
    const p = new Float64Array(POINTS * 2);
    const set = (i, x, y) => { p[i * 2] = x; p[i * 2 + 1] = y; };
    set(FRONT, 0.25, 0.46); set(BACK, -0.25, 0.46); set(TOP, 0, 0.68); set(HEAD, 0.37, 0.70);
    set(TAIL, -0.38, 0.66); set(F_KNEE, 0.30, 0.22); set(F_FOOT, 0.25, 0); set(B_KNEE, -0.20, 0.22); set(B_FOOT, -0.25, 0);
    return p;
  }

  function pull(pos, a, b, length, stiffness) {
    const wa = INV_MASS[a], wb = INV_MASS[b];
    const dx = pos[b * 2] - pos[a * 2], dy = pos[b * 2 + 1] - pos[a * 2 + 1];
    const distance = Math.sqrt(dx * dx + dy * dy) + 1e-9;
    const share = (stiffness / (wa + wb)) * (1 - length / distance);
    const mx = dx * share, my = dy * share;
    pos[a * 2] += mx * wa; pos[a * 2 + 1] += my * wa;
    pos[b * 2] -= mx * wb; pos[b * 2 + 1] -= my * wb;
  }

  class World {
    constructor() {
      this.position = restPose();
      this.previous = Float64Array.from(this.position);
      this.activation = REST_ACTIVATION.slice();
      this.target = muscleLength(this.activation);
      this.grounded = [false, false];
      this.assemble();
      for (let i = 0; i < 60; i += 1) this.step();
      this.previous = Float64Array.from(this.position);
    }

    assemble() {
      const pos = this.position;
      for (let it = 0; it < 300; it += 1) {
        for (const [a, b, l] of BONES) pull(pos, a, b, l, 0.9);
        for (let m = 0; m < MUSCLES; m += 1) pull(pos, MUSCLE_SPECS[m][0], MUSCLE_SPECS[m][1], this.target[m], 0.9);
      }
      const turn = -Math.atan2(pos[FRONT * 2 + 1] - pos[BACK * 2 + 1], pos[FRONT * 2] - pos[BACK * 2]);
      const cos = Math.cos(turn), sin = Math.sin(turn), ox = pos[BACK * 2], oy = pos[BACK * 2 + 1];
      let minY = Infinity;
      for (let i = 0; i < POINTS; i += 1) {
        const x = pos[i * 2] - ox, y = pos[i * 2 + 1] - oy;
        pos[i * 2] = x * cos - y * sin; pos[i * 2 + 1] = x * sin + y * cos;
        minY = Math.min(minY, pos[i * 2 + 1]);
      }
      for (let i = 0; i < POINTS; i += 1) pos[i * 2 + 1] -= minY - 0.01;
      this.previous = Float64Array.from(pos);
    }

    setTarget(target) {
      for (let i = 0; i < MUSCLES; i += 1) this.activation[i] += MUSCLE_RESPONSE * (target[i] - this.activation[i]);
      this.target = muscleLength(this.activation);
    }

    step() {
      const pos = this.position, prev = this.previous, n = POINTS * 2;
      const next = new Float64Array(n);
      for (let i = 0; i < n; i += 1) {
        let v = (pos[i] - prev[i]) * DAMPING;
        if (i % 2 === 1) v -= GRAVITY * SUBSTEP * SUBSTEP;
        next[i] = pos[i] + v;
      }
      this.previous = Float64Array.from(pos);
      const before = this.previous;
      for (let it = 0; it < ITERATIONS; it += 1) {
        for (const [a, b, l] of BONES) pull(next, a, b, l, BONE_STIFFNESS);
        for (let m = 0; m < MUSCLES; m += 1) pull(next, MUSCLE_SPECS[m][0], MUSCLE_SPECS[m][1], this.target[m], MUSCLE_STIFFNESS);
        for (let i = 0; i < POINTS; i += 1) {
          if (next[i * 2 + 1] < 0) {
            next[i * 2 + 1] = 0;
            next[i * 2] -= (next[i * 2] - before[i * 2]) * FLOOR_FRICTION;
          }
        }
      }
      this.position = next;
      this.grounded = [next[F_FOOT * 2 + 1] <= 0.004, next[B_FOOT * 2 + 1] <= 0.004];
    }
  }

  // ---- brain ---------------------------------------------------------------
  function forward(vector, sizes, inputs) {
    let values = inputs, offset = 0;
    for (let layer = 0; layer < sizes.length - 1; layer += 1) {
      const a = sizes[layer], b = sizes[layer + 1];
      const out = new Float64Array(b);
      for (let o = 0; o < b; o += 1) out[o] = vector[offset + a * b + o];
      for (let i = 0; i < a; i += 1) {
        const x = values[i];
        if (x === 0) continue;
        const base = offset + i * b;
        for (let o = 0; o < b; o += 1) out[o] += x * vector[base + o];
      }
      offset += a * b + b;
      const last = layer === sizes.length - 2;
      for (let o = 0; o < b; o += 1) out[o] = last ? 0.5 + 0.5 * Math.tanh(out[o]) : Math.max(0, out[o]);
      values = out;
    }
    return values;
  }

  // ---- ears ----------------------------------------------------------------
  const KINDS = ["kick", "snare", "hat"], GRID = 0.01, POLICY_DT = 1 / 30;
  const KIND_WEIGHT = { kick: 2.0, snare: 1.5, hat: 0.7 };
  const EAR_FEATURES = 12;

  function onsetSignal(hits, duration) {
    const n = Math.floor(duration / GRID) + 2, signal = new Float64Array(n);
    for (const kind of KINDS) {
      const w = KIND_WEIGHT[kind];
      for (const h of hits[kind] || []) {
        const start = Math.ceil(h / GRID - 1e-9);
        const stop = Math.min(n, start + 70);
        for (let i = Math.max(0, start); i < stop; i += 1) signal[i] += w * Math.exp(-(i * GRID - h) / 0.03);
      }
    }
    return signal;
  }

  function estimatePeriod(signal, index) {
    const lo = Math.max(0, index - 500), m = index + 1 - lo;
    if (m < 250) return null;
    const maxLag = Math.min(320, m - 100);
    if (maxLag < 90) return null;
    const energy = new Float64Array(m + 1);
    for (let i = 0; i < m; i += 1) energy[i + 1] = energy[i] + signal[lo + i] * signal[lo + i];
    const corr = new Float64Array(maxLag - 89);
    let best = -Infinity;
    for (let lag = 90; lag <= maxLag; lag += 1) {
      let auto = 0;
      for (let i = lag; i < m; i += 1) auto += signal[lo + i] * signal[lo + i - lag];
      const c = auto / (Math.sqrt((energy[m] - energy[lag]) * energy[m - lag]) + 1e-9);
      corr[lag - 90] = c;
      if (c > best) best = c;
    }
    if (best < 0.35) return null;
    for (let p = 0; p < corr.length; p += 1) {
      const left = p > 0 ? corr[p - 1] : -1, right = p + 1 < corr.length ? corr[p + 1] : -1;
      if (corr[p] >= 0.9 * best && corr[p] >= left && corr[p] >= right) return (p + 90) * GRID;
    }
    let arg = 0;
    for (let p = 1; p < corr.length; p += 1) if (corr[p] > corr[arg]) arg = p;
    return (arg + 90) * GRID;
  }

  function upperBound(arr, x) { let lo = 0, hi = arr.length; while (lo < hi) { const mid = (lo + hi) >> 1; if (arr[mid] <= x) lo = mid + 1; else hi = mid; } return lo; }

  /** Causal listener: ``at(step)`` must be called with step = 0, 1, 2, ... in order. */
  function makeEars(hits, duration, deaf) {
    const signal = onsetSignal(hits, duration);
    const times = KINDS.map((k) => Float64Array.from(hits[k] || []).sort());
    let period = null;
    return function at(step) {
      const out = new Float64Array(EAR_FEATURES);
      if (deaf) return out;
      const t = step * POLICY_DT;
      if (step % 4 === 0) period = estimatePeriod(signal, Math.floor(t / GRID));
      for (let k = 0; k < 3; k += 1) {
        const arr = times[k], seen = upperBound(arr, t), base = k * 4;
        if (seen) out[base] = Math.exp(-(t - arr[seen - 1]) / 0.12);
        if (period === null) continue;
        out[base + 3] = period - 2;
        const first = upperBound(arr, t - period);
        if (first < seen) {
          const wait = arr[first] + period - t;
          out[base + 1] = Math.min(1, Math.max(0, 1 - wait / 0.5));
          out[base + 2] = Math.exp(-0.5 * (wait / 0.06) * (wait / 0.06));
        }
      }
      return out;
    };
  }

  // ---- play a whole song ---------------------------------------------------
  /**
   * hits: {kick:[], snare:[], hat:[]} in seconds. brain: {vector: Float32Array|Float64Array, sizes}.
   * Returns {frames: Float32Array(count*18) every other physics step, strikes: [seconds],
   * activation: Float32Array(policySteps*6)}.
   */
  function danceSong(hits, duration, brain, options) {
    const opts = options || {};
    const policySteps = Math.floor(duration / (SUBSTEP * POLICY_EVERY));
    const ears = makeEars(hits, duration, !!opts.deaf);
    const world = new World();
    const frames = new Float32Array(policySteps * POLICY_EVERY / 2 * POINTS * 2);
    const activation = new Float32Array(policySteps * MUSCLES);
    const strikes = [];
    let angle = 0, step = 0;
    for (let n = 0; n < policySteps; n += 1) {
      const pos = world.position, prev = world.previous;
      const lx = pos[FRONT * 2] - pos[BACK * 2], ly = pos[FRONT * 2 + 1] - pos[BACK * 2 + 1];
      const newAngle = Math.atan2(ly, lx);
      const inputs = new Float64Array(brain.sizes[0]);
      inputs.set(ears(n), 0);
      let c = EAR_FEATURES;
      inputs[c++] = pos[TOP * 2 + 1] - 0.5;
      inputs[c++] = newAngle;
      inputs[c++] = (pos[TOP * 2] - prev[TOP * 2]) / SUBSTEP;
      inputs[c++] = ((pos[TOP * 2 + 1] - prev[TOP * 2 + 1]) / SUBSTEP) * 0.5;
      inputs[c++] = world.grounded[0] ? 1 : 0;
      inputs[c++] = world.grounded[1] ? 1 : 0;
      inputs[c++] = ((newAngle - angle) / (SUBSTEP * POLICY_EVERY)) * 0.2;
      for (let m = 0; m < MUSCLES; m += 1) inputs[c++] = world.activation[m] - 0.5;
      angle = newAngle;
      world.setTarget(forward(brain.vector, brain.sizes, inputs));
      for (let m = 0; m < MUSCLES; m += 1) activation[n * MUSCLES + m] = world.activation[m];
      for (let k = 0; k < POLICY_EVERY; k += 1) {
        const was = world.grounded.slice();
        const heights = [world.position[F_FOOT * 2 + 1], world.position[B_FOOT * 2 + 1]];
        world.step();
        const drops = [(heights[0] - world.position[F_FOOT * 2 + 1]) / SUBSTEP, (heights[1] - world.position[B_FOOT * 2 + 1]) / SUBSTEP];
        for (let f = 0; f < 2; f += 1) {
          if (world.grounded[f] && !was[f] && drops[f] > STRIKE_SPEED) { strikes.push(Math.round(step * SUBSTEP * 1000) / 1000); break; }
        }
        if (step % 2 === 0) frames.set(world.position, (step / 2) * POINTS * 2);
        step += 1;
      }
    }
    return { frames, strikes, activation };
  }

  const api = { POINTS, MUSCLES, SUBSTEP, POLICY_EVERY, World, forward, makeEars, estimatePeriod, onsetSignal, danceSong, EAR_FEATURES };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.DancerEngine = api;
}(typeof self !== "undefined" ? self : this));
