/*
 * Atlas Model Lab, browser engine for the sound machine.
 * Plain JavaScript, no dependencies. It repeats, step for step, the arithmetic of
 * src/atlas_model_lab/sounds/representation.py (render) and vae.py (decode), so a code sent
 * through this file and through Python gives the same drum hit. web/sound-machine/test checks that.
 *
 * Weights arrive as one float32 block in this order: feature_mean (all features), then for each decoder
 * layer weights (inputs x outputs, row-major) and bias.
 */
(function (root) {
  "use strict";

  const SAMPLE_RATE = 44100;
  const LENGTH = 688 * 32;
  const N_FFT = 512;
  const HOP = 128;
  const N_BANDS = 28;
  const N_STEPS = 44;
  const BAND_LOW_HZ = 300;
  const BAND_HIGH_HZ = 19000;
  const TIME_WARP = 3;
  const FLOOR_DB = -80;
  const DB_CENTRE = -40;
  const DB_SPREAD = 30;
  const TONE_STEPS = 32;
  const TONE_WARP = 3;
  const TONE_PITCH_CENTRE = Math.log(90);
  const TONE_PITCH_SPREAD = 0.6;
  const TONE_DB_CENTRE = -35;
  const TONE_DB_SPREAD = 25;
  const TONE_GATE_DB = -66;
  const TONE_DRIVE_CENTRE = Math.log(2);
  const TONE_DRIVE_SPREAD = 1;
  const RING_CENTRE = 0.3;
  const RING_SPREAD = 0.3;
  const RING_GAIN = 3;
  const METAL_RATIOS = [205.3, 304.4, 369.6, 522.7, 540.0, 800.0];
  const TONE_START_PHASE = Math.PI / 3;
  const TONE_ATTACK = 0.0005;
  const SPLIT_START_HZ = 260;
  const SPLIT_END_HZ = 400;
  const OUTPUT_PEAK = 0.89;
  const N_TONE = 3 * TONE_STEPS + 1;
  const N_HIGH = N_BANDS * N_STEPS;
  const N_FEATURES = N_TONE + N_HIGH;
  const FRAMES = Math.floor(LENGTH / HOP) + 1;
  const BINS = N_FFT / 2 + 1;

  function decodeBase64Float32(text) {
    const binary = atob(text);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
    return new Float32Array(bytes.buffer);
  }

  // ---- the decoder network ------------------------------------------------------------------
  function unpack(block, sizes) {
    const mean = block.subarray(0, sizes[sizes.length - 1]);
    let offset = mean.length;
    const layers = [];
    for (let layer = 0; layer < sizes.length - 1; layer += 1) {
      const inputs = sizes[layer], outputs = sizes[layer + 1];
      const weights = block.subarray(offset, offset + inputs * outputs);
      offset += inputs * outputs;
      const bias = block.subarray(offset, offset + outputs);
      offset += outputs;
      layers.push({ inputs, outputs, weights, bias });
    }
    if (offset !== block.length) throw new Error("weight block has the wrong length");
    return { sizes, mean, layers };
  }

  function decode(model, code, family) {
    let values = new Float64Array(code.length + family.length);
    values.set(code, 0);
    values.set(family, code.length);
    for (let index = 0; index < model.layers.length; index += 1) {
      const layer = model.layers[index];
      const out = new Float64Array(layer.outputs);
      for (let j = 0; j < layer.outputs; j += 1) out[j] = layer.bias[j];
      for (let i = 0; i < layer.inputs; i += 1) {
        const value = values[i];
        if (value === 0) continue;
        const row = i * layer.outputs;
        for (let j = 0; j < layer.outputs; j += 1) out[j] += value * layer.weights[row + j];
      }
      if (index < model.layers.length - 1) for (let j = 0; j < out.length; j += 1) if (out[j] < 0) out[j] = 0;
      values = out;
    }
    for (let j = 0; j < values.length; j += 1) values[j] += model.mean[j];
    return values;
  }

  // ---- fixed tables (the same formulas as the Python) ----------------------------------------
  function geomspace(low, high, count) {
    const out = new Float64Array(count);
    for (let i = 0; i < count; i += 1) out[i] = Math.exp(Math.log(low) + (Math.log(high) - Math.log(low)) * i / (count - 1));
    return out;
  }
  const CENTRES = geomspace(BAND_LOW_HZ, BAND_HIGH_HZ, N_BANDS);
  const STEP_TIMES = (function () {
    const out = new Float64Array(N_STEPS);
    for (let i = 0; i < N_STEPS; i += 1) {
      const unit = i / (N_STEPS - 1);
      out[i] = (Math.exp(TIME_WARP * unit) - 1) / (Math.exp(TIME_WARP) - 1) * (LENGTH / SAMPLE_RATE);
    }
    return out;
  })();
  const WINDOW = (function () {
    const out = new Float64Array(N_FFT);
    for (let n = 0; n < N_FFT; n += 1) out[n] = 0.5 - 0.5 * Math.cos(2 * Math.PI * n / N_FFT);
    return out;
  })();
  let windowPower = 0;
  for (let n = 0; n < N_FFT; n += 1) windowPower += WINDOW[n] * WINDOW[n];
  const OVERLAP = windowPower / HOP;
  const AIR = (function () {
    const out = new Float64Array(BINS);
    for (let k = 0; k < BINS; k += 1) {
      const hertz = k * SAMPLE_RATE / N_FFT;
      const ramp = Math.min(1, Math.max(0, (hertz - SPLIT_START_HZ) / (SPLIT_END_HZ - SPLIT_START_HZ)));
      out[k] = 0.5 - 0.5 * Math.cos(Math.PI * ramp);
    }
    return out;
  })();
  // each FFT bin takes its loudness from two neighbouring bands, spread smoothly in pitch
  const SPREAD = (function () {
    const lower = new Int32Array(BINS), fraction = new Float64Array(BINS);
    for (let k = 0; k < BINS; k += 1) {
      const hertz = Math.max(k * SAMPLE_RATE / N_FFT, 1);
      const x = Math.log(hertz);
      let position;
      if (x <= Math.log(CENTRES[0])) position = 0;
      else if (x >= Math.log(CENTRES[N_BANDS - 1])) position = N_BANDS - 1;
      else {
        let b = 0;
        while (Math.log(CENTRES[b + 1]) < x) b += 1;
        position = b + (x - Math.log(CENTRES[b])) / (Math.log(CENTRES[b + 1]) - Math.log(CENTRES[b]));
      }
      const low = Math.min(Math.floor(position), N_BANDS - 2);
      lower[k] = low;
      fraction[k] = position - low;
    }
    return { lower, fraction };
  })();
  const TONE_TIMES = (function () {
    const out = new Float64Array(TONE_STEPS);
    for (let i = 0; i < TONE_STEPS; i += 1) {
      const unit = i / (TONE_STEPS - 1);
      out[i] = (Math.exp(TONE_WARP * unit) - 1) / (Math.exp(TONE_WARP) - 1) * (LENGTH / SAMPLE_RATE);
    }
    return out;
  })();

  // ---- FFT (radix 2, 512 points) -------------------------------------------------------------
  const COS = new Float64Array(N_FFT / 2), SIN = new Float64Array(N_FFT / 2);
  for (let i = 0; i < N_FFT / 2; i += 1) { COS[i] = Math.cos(2 * Math.PI * i / N_FFT); SIN[i] = Math.sin(2 * Math.PI * i / N_FFT); }
  const REVERSED = (function () {
    const out = new Uint16Array(N_FFT), bits = Math.log2(N_FFT);
    for (let i = 0; i < N_FFT; i += 1) { let r = 0; for (let b = 0; b < bits; b += 1) if (i & (1 << b)) r |= 1 << (bits - 1 - b); out[i] = r; }
    return out;
  })();
  function fft(re, im, inverse) {
    for (let i = 0; i < N_FFT; i += 1) {
      const j = REVERSED[i];
      if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    for (let size = 2; size <= N_FFT; size *= 2) {
      const half = size / 2, step = N_FFT / size;
      for (let start = 0; start < N_FFT; start += size) {
        for (let k = 0; k < half; k += 1) {
          const wr = COS[k * step], wi = inverse ? SIN[k * step] : -SIN[k * step];
          const a = start + k, b = a + half;
          const tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
          re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
        }
      }
    }
  }

  // ---- making a sound from features ----------------------------------------------------------
  // a sine whose pitch (ln Hz), loudness (dB) and drive (ln d, tanh squashing) follow three curves
  function renderTone(logPitch, db, logDrive) {
    const out = new Float64Array(LENGTH);
    let phase = TONE_START_PHASE, segment = 0;
    for (let n = 0; n < LENGTH; n += 1) {
      const seconds = n / SAMPLE_RATE;
      while (segment < TONE_STEPS - 2 && TONE_TIMES[segment + 1] < seconds) segment += 1;
      const span = TONE_TIMES[segment + 1] - TONE_TIMES[segment];
      const f = Math.min(1, Math.max(0, (seconds - TONE_TIMES[segment]) / span));
      const hertz = Math.exp(logPitch[segment] * (1 - f) + logPitch[segment + 1] * f);
      phase += 2 * Math.PI * hertz / SAMPLE_RATE;
      const level = db[segment] * (1 - f) + db[segment + 1] * f;
      const gate = Math.min(1, Math.max(0, (level - TONE_GATE_DB - 4) / 4 + 1));
      const attack = Math.min(seconds / TONE_ATTACK, 1);
      const drive = Math.exp(logDrive[segment] * (1 - f) + logDrive[segment + 1] * f);
      out[n] = Math.pow(10, level / 20) * gate * attack * Math.tanh(drive * Math.sin(phase)) / Math.tanh(drive);
    }
    return out;
  }

  function stepGains(db) {
    // db: N_STEPS x N_BANDS (row-major by step). Returns FRAMES x BINS gains.
    const gains = new Float64Array(FRAMES * BINS);
    const perBand = new Float64Array(N_BANDS);
    for (let frame = 0; frame < FRAMES; frame += 1) {
      const time = frame * HOP / SAMPLE_RATE;
      let upper = 0;
      while (upper < N_STEPS - 1 && STEP_TIMES[upper] < time) upper += 1;
      let maximum = -Infinity;
      for (let band = 0; band < N_BANDS; band += 1) {
        let value;
        if (time <= STEP_TIMES[0]) value = db[band];
        else if (time >= STEP_TIMES[N_STEPS - 1]) value = db[(N_STEPS - 1) * N_BANDS + band];
        else {
          const lowerStep = upper - 1;
          const f = (time - STEP_TIMES[lowerStep]) / (STEP_TIMES[upper] - STEP_TIMES[lowerStep]);
          value = db[lowerStep * N_BANDS + band] * (1 - f) + db[upper * N_BANDS + band] * f;
        }
        perBand[band] = Math.min(20, Math.max(FLOOR_DB, value));
        if (perBand[band] > maximum) maximum = perBand[band];
      }
      if (maximum <= FLOOR_DB + 0.01) continue;
      for (let k = 0; k < BINS; k += 1) {
        const lower = SPREAD.lower[k], fraction = SPREAD.fraction[k];
        const level = perBand[lower] * (1 - fraction) + perBand[lower + 1] * fraction;
        gains[frame * BINS + k] = Math.pow(10, level / 20) * AIR[k];
      }
    }
    return gains;
  }

  function shapeNoise(db, noise) {
    const gains = stepGains(db);
    const out = new Float64Array(LENGTH + N_FFT);
    const re = new Float64Array(N_FFT), im = new Float64Array(N_FFT);
    for (let frame = 0; frame < FRAMES; frame += 1) {
      const start = frame * HOP - N_FFT / 2;
      for (let n = 0; n < N_FFT; n += 1) {
        const index = start + n;
        re[n] = index >= 0 && index < LENGTH ? noise[index] * WINDOW[n] : 0;
        im[n] = 0;
      }
      fft(re, im, false);
      for (let k = 0; k < BINS; k += 1) { const g = gains[frame * BINS + k]; re[k] *= g; im[k] *= g; }
      for (let k = 1; k < N_FFT / 2; k += 1) { re[N_FFT - k] = re[k]; im[N_FFT - k] = -im[k]; }
      im[0] = 0; im[N_FFT / 2] = 0;
      fft(re, im, true);
      for (let n = 0; n < N_FFT; n += 1) out[frame * HOP + n] += re[n] / N_FFT * WINDOW[n];
    }
    const result = new Float64Array(LENGTH);
    for (let n = 0; n < LENGTH; n += 1) result[n] = out[N_FFT / 2 + n] / OVERLAP;
    return result;
  }

  function highpass(values, cutoff) {
    const omega = 2 * Math.PI * cutoff / SAMPLE_RATE;
    const alpha = Math.sin(omega) / Math.SQRT2, cosine = Math.cos(omega), a0 = 1 + alpha;
    const b0 = (1 + cosine) / 2 / a0, b1 = -(1 + cosine) / a0, b2 = b0, a1 = -2 * cosine / a0, a2 = (1 - alpha) / a0;
    const out = new Float64Array(values.length);
    let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    for (let n = 0; n < values.length; n += 1) {
      const x0 = values[n];
      const y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
      out[n] = y0; x2 = x1; x1 = x0; y2 = y1; y1 = y0;
    }
    return out;
  }

  function finish(values) {
    const out = highpass(values, 25);
    const tail = Math.floor(0.04 * SAMPLE_RATE);
    for (let i = 0; i < tail; i += 1) out[LENGTH - tail + i] *= 0.5 + 0.5 * Math.cos(Math.PI * i / (tail - 1));
    let peak = 0;
    for (let n = 0; n < LENGTH; n += 1) if (Math.abs(out[n]) > peak) peak = Math.abs(out[n]);
    if (peak > 1e-9) for (let n = 0; n < LENGTH; n += 1) out[n] *= OUTPUT_PEAK / peak;
    return out;
  }

  // six square waves at the ratios of an analogue hi-hat, scaled to unit variance
  function metal(stretch) {
    const out = new Float64Array(LENGTH);
    for (let index = 0; index < METAL_RATIOS.length; index += 1) {
      const step = 2 * Math.PI * METAL_RATIOS[index] * stretch / SAMPLE_RATE, shift = 1.7 * index;
      for (let n = 0; n < LENGTH; n += 1) out[n] += Math.sign(Math.sin(step * n + shift));
    }
    const scale = 1 / Math.sqrt(METAL_RATIOS.length);
    for (let n = 0; n < LENGTH; n += 1) out[n] *= scale;
    return out;
  }

  function render(features, noise, stretch) {
    const n32 = TONE_STEPS;
    const logPitch = new Float64Array(n32), toneDb = new Float64Array(n32), logDrive = new Float64Array(n32);
    for (let i = 0; i < n32; i += 1) {
      logPitch[i] = features[i] * TONE_PITCH_SPREAD + TONE_PITCH_CENTRE;
      toneDb[i] = features[n32 + i] * TONE_DB_SPREAD + TONE_DB_CENTRE;
      logDrive[i] = features[2 * n32 + i] * TONE_DRIVE_SPREAD + TONE_DRIVE_CENTRE;
    }
    const ring = Math.min(1, Math.max(0, features[3 * n32] * RING_SPREAD + RING_CENTRE) * RING_GAIN);
    const db = new Float64Array(N_HIGH);
    for (let i = 0; i < N_HIGH; i += 1) db[i] = features[N_TONE + i] * DB_SPREAD + DB_CENTRE;
    let excitation = noise;
    if (ring > 0.05) {
      const clang = metal(stretch === undefined ? 1 : stretch);
      const keep = Math.sqrt(1 - ring), add = Math.sqrt(ring);
      excitation = new Float64Array(LENGTH);
      for (let n = 0; n < LENGTH; n += 1) excitation[n] = keep * noise[n] + add * clang[n];
    }
    const tone = renderTone(logPitch, toneDb, logDrive), air = shapeNoise(db, excitation);
    const mix = new Float64Array(LENGTH);
    for (let n = 0; n < LENGTH; n += 1) mix[n] = tone[n] + air[n];
    return finish(mix);
  }

  // ---- random numbers (so a saved seed gives the same sound again) ---------------------------
  function rng(seed) {
    let state = seed >>> 0;
    const uniform = () => {
      state = (state + 0x6D2B79F5) >>> 0;
      let t = state;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    let spare = null;
    const gauss = () => {
      if (spare !== null) { const s = spare; spare = null; return s; }
      let u = 0; while (u === 0) u = uniform();
      const v = uniform(), radius = Math.sqrt(-2 * Math.log(u));
      spare = radius * Math.sin(2 * Math.PI * v);
      return radius * Math.cos(2 * Math.PI * v);
    };
    return { uniform, gauss };
  }

  function makeNoise(seed) {
    const generator = rng(seed), noise = new Float64Array(LENGTH);
    for (let n = 0; n < LENGTH; n += 1) noise[n] = generator.gauss();
    return noise;
  }

  // ---- sliders --------------------------------------------------------------------------------
  // knobs: { centre[Z], reading[Z][k], steer[Z][k], wild[Z][2] }
  function readings(knobs, code) {
    const k = knobs.reading[0].length, out = new Float64Array(k);
    for (let j = 0; j < k; j += 1) { let sum = 0; for (let i = 0; i < code.length; i += 1) sum += (code[i] - knobs.centre[i]) * knobs.reading[i][j]; out[j] = sum; }
    return out;
  }
  function wildReadings(knobs, code) {
    const out = new Float64Array(2);
    for (let j = 0; j < 2; j += 1) { let sum = 0; for (let i = 0; i < code.length; i += 1) sum += code[i] * knobs.wild[i][j]; out[j] = sum; }
    return out;
  }
  function moveSlider(knobs, code, index, target) {
    const next = Float64Array.from(code), delta = target - readings(knobs, code)[index];
    for (let i = 0; i < next.length; i += 1) next[i] += knobs.steer[i][index] * delta;
    return next;
  }
  function moveWild(knobs, code, index, target) {
    const next = Float64Array.from(code), delta = target - wildReadings(knobs, code)[index];
    for (let i = 0; i < next.length; i += 1) next[i] += knobs.wild[i][index] * delta;
    return next;
  }

  // ---- files -----------------------------------------------------------------------------------
  function wavBytes(samples, bits) {
    const width = bits / 8, size = samples.length * width;
    const buffer = new ArrayBuffer(44 + size), view = new DataView(buffer);
    const text = (offset, string) => { for (let i = 0; i < string.length; i += 1) view.setUint8(offset + i, string.charCodeAt(i)); };
    text(0, "RIFF"); view.setUint32(4, 36 + size, true); text(8, "WAVE"); text(12, "fmt ");
    view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
    view.setUint32(24, SAMPLE_RATE, true); view.setUint32(28, SAMPLE_RATE * width, true);
    view.setUint16(32, width, true); view.setUint16(34, bits, true); text(36, "data"); view.setUint32(40, size, true);
    for (let n = 0; n < samples.length; n += 1) {
      const clipped = Math.max(-1, Math.min(1, samples[n]));
      if (bits === 16) view.setInt16(44 + 2 * n, Math.round(clipped * 32767), true);
      else {
        const value = Math.round(clipped * 8388607);
        view.setUint8(44 + 3 * n, value & 255); view.setUint8(45 + 3 * n, (value >> 8) & 255); view.setUint8(46 + 3 * n, (value >> 16) & 255);
      }
    }
    return new Uint8Array(buffer);
  }

  const CRC_TABLE = (function () {
    const table = new Uint32Array(256);
    for (let n = 0; n < 256; n += 1) { let c = n; for (let k = 0; k < 8; k += 1) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1; table[n] = c >>> 0; }
    return table;
  })();
  function crc32(bytes) { let c = 0xFFFFFFFF; for (let n = 0; n < bytes.length; n += 1) c = CRC_TABLE[(c ^ bytes[n]) & 255] ^ (c >>> 8); return (c ^ 0xFFFFFFFF) >>> 0; }

  // a zip with the files stored, not compressed: WAV files barely shrink, and this stays tiny
  function zipBytes(files) {
    const encoder = new TextEncoder(), parts = [], central = [];
    let offset = 0;
    files.forEach((file) => {
      const name = encoder.encode(file.name), crc = crc32(file.data);
      const local = new DataView(new ArrayBuffer(30));
      local.setUint32(0, 0x04034b50, true); local.setUint16(4, 20, true); local.setUint16(8, 0, true);
      local.setUint16(10, 0, true); local.setUint16(12, 0x21, true); local.setUint32(14, crc, true);
      local.setUint32(18, file.data.length, true); local.setUint32(22, file.data.length, true); local.setUint16(26, name.length, true);
      parts.push(new Uint8Array(local.buffer), name, file.data);
      const entry = new DataView(new ArrayBuffer(46));
      entry.setUint32(0, 0x02014b50, true); entry.setUint16(4, 20, true); entry.setUint16(6, 20, true);
      entry.setUint16(14, 0x21, true); entry.setUint32(16, crc, true);
      entry.setUint32(20, file.data.length, true); entry.setUint32(24, file.data.length, true);
      entry.setUint16(28, name.length, true); entry.setUint32(42, offset, true);
      central.push(new Uint8Array(entry.buffer), name);
      offset += 30 + name.length + file.data.length;
    });
    const centralSize = central.reduce((sum, part) => sum + part.length, 0);
    const end = new DataView(new ArrayBuffer(22));
    end.setUint32(0, 0x06054b50, true); end.setUint16(8, files.length, true); end.setUint16(10, files.length, true);
    end.setUint32(12, centralSize, true); end.setUint32(16, offset, true);
    const all = parts.concat(central, [new Uint8Array(end.buffer)]);
    const out = new Uint8Array(all.reduce((sum, part) => sum + part.length, 0));
    let position = 0;
    all.forEach((part) => { out.set(part, position); position += part.length; });
    return out;
  }

  // a picture of a sound for the page: loudness in dB (0 = loudest point) per frame and FFT bin
  function spectrum(audio) {
    const db = new Float32Array(FRAMES * BINS);
    const re = new Float64Array(N_FFT), im = new Float64Array(N_FFT);
    let top = -Infinity;
    for (let frame = 0; frame < FRAMES; frame += 1) {
      const start = frame * HOP - N_FFT / 2;
      for (let n = 0; n < N_FFT; n += 1) {
        const index = start + n;
        re[n] = index >= 0 && index < LENGTH ? audio[index] * WINDOW[n] : 0;
        im[n] = 0;
      }
      fft(re, im, false);
      for (let k = 0; k < BINS; k += 1) {
        const value = 10 * Math.log10((re[k] * re[k] + im[k] * im[k]) / windowPower + 1e-12);
        db[frame * BINS + k] = value;
        if (value > top) top = value;
      }
    }
    for (let i = 0; i < db.length; i += 1) db[i] -= top;
    return db;
  }

  function levels(audio) {
    let peak = 0, sum = 0;
    for (let n = 0; n < audio.length; n += 1) { const a = Math.abs(audio[n]); if (a > peak) peak = a; sum += audio[n] * audio[n]; }
    return { peak: 20 * Math.log10(peak + 1e-12), rms: 10 * Math.log10(sum / audio.length + 1e-12) };
  }

  const api = {
    SAMPLE_RATE, LENGTH, N_FEATURES, N_TONE, N_STEPS, N_BANDS, FRAMES, BINS, FLOOR_DB,
    decodeBase64Float32, unpack, decode, render, shapeNoise, renderTone, makeNoise, rng,
    readings, wildReadings, moveSlider, moveWild, wavBytes, zipBytes, crc32, spectrum, levels,
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.SoundMachine = api;
})(typeof self !== "undefined" ? self : this);
