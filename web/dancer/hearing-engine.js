/*
 * Atlas Model Lab, browser engine for the hearing network.
 * Plain JavaScript, no dependencies. It repeats, step by step, what
 * src/atlas_model_lab/hearing/ does in Python: sound -> log-mel picture -> onsets ->
 * two 32 x 28 pictures -> Dense/ReLU, Dense/ReLU, Dense/sigmoid. Weights arrive as one float32
 * block in the order w0, b0, w1, b1, w2, b2 (weights row-major, shape inputs x outputs).
 */
(function (root) {
  "use strict";

  const SAMPLE_RATE = 22050, N_FFT = 512, HOP = 128, N_MEL = 32;
  const F_MIN = 40, F_MAX = 10000, PATCH_FRAMES = 28, PRE_FRAMES = 2;
  const FLOOR_DB = -10, RANGE_DB = 60, EPSILON = 1e-10;
  const MEDIAN_SECONDS = 0.4, MIN_GAP_SECONDS = 0.03, THRESHOLD_OFFSET = 6;
  const FLUX_RANGE_DB = 30;
  const SIZES = [2 * N_MEL * PATCH_FRAMES, 192, 96, 3];
  const DRUMS = ["kick", "snare", "hat"];

  const hzToMel = (f) => 2595 * Math.log10(1 + f / 700);
  const melToHz = (m) => 700 * (Math.pow(10, m / 2595) - 1);

  function melFilterbank() {
    const bins = N_FFT / 2 + 1;
    const lo = hzToMel(F_MIN), hi = hzToMel(F_MAX), edges = [];
    for (let i = 0; i < N_MEL + 2; i += 1) edges.push(melToHz(lo + ((hi - lo) * i) / (N_MEL + 1)));
    const bank = [];
    for (let band = 0; band < N_MEL; band += 1) {
      const row = new Float64Array(bins);
      const [low, centre, high] = [edges[band], edges[band + 1], edges[band + 2]];
      for (let bin = 0; bin < bins; bin += 1) {
        const hz = (bin * SAMPLE_RATE) / N_FFT;
        row[bin] = Math.max(0, Math.min((hz - low) / (centre - low), (high - hz) / (high - centre)));
      }
      bank.push(row);
    }
    return bank;
  }

  const BANK = melFilterbank();
  const WINDOW = new Float64Array(N_FFT).map((_, n) => 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / N_FFT));
  const COS = new Float64Array(N_FFT / 2).map((_, k) => Math.cos((2 * Math.PI * k) / N_FFT));
  const SIN = new Float64Array(N_FFT / 2).map((_, k) => -Math.sin((2 * Math.PI * k) / N_FFT));

  function fft(re, im) { // in-place radix-2, length N_FFT
    const n = re.length;
    for (let i = 1, j = 0; i < n; i += 1) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
    }
    for (let size = 2; size <= n; size <<= 1) {
      const half = size >> 1, step = n / size;
      for (let start = 0; start < n; start += size) {
        for (let k = 0; k < half; k += 1) {
          const wr = COS[k * step], wi = SIN[k * step];
          const a = start + k, b = a + half;
          const tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
          re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
        }
      }
    }
  }

  /** The sound as a grid of decibels: an array of frames, each a Float64Array(32). */
  function logMel(samples) {
    const length = samples.length, half = N_FFT / 2;
    const padded = new Float64Array(length + N_FFT);
    for (let i = 0; i < padded.length; i += 1) {
      let source = i - half; // reflect without repeating the edge sample, like numpy
      if (source < 0) source = -source;
      if (source > length - 1) source = 2 * (length - 1) - source;
      padded[i] = samples[Math.max(0, Math.min(length - 1, source))];
    }
    const frames = Math.ceil((padded.length - N_FFT + 1) / HOP);
    const grid = [];
    const re = new Float64Array(N_FFT), im = new Float64Array(N_FFT), power = new Float64Array(N_FFT / 2 + 1);
    for (let frame = 0; frame < frames; frame += 1) {
      const offset = frame * HOP;
      for (let n = 0; n < N_FFT; n += 1) { re[n] = padded[offset + n] * WINDOW[n]; im[n] = 0; }
      fft(re, im);
      for (let bin = 0; bin <= N_FFT / 2; bin += 1) power[bin] = re[bin] * re[bin] + im[bin] * im[bin];
      const row = new Float64Array(N_MEL);
      for (let band = 0; band < N_MEL; band += 1) {
        let sum = 0;
        const weights = BANK[band];
        for (let bin = 0; bin <= N_FFT / 2; bin += 1) sum += power[bin] * weights[bin];
        row[band] = 10 * Math.log10(sum + EPSILON);
      }
      grid.push(row);
    }
    return grid;
  }

  function spectralFlux(grid) {
    const clipped = grid.map((row) => row.map((v) => Math.max(v, FLOOR_DB)));
    return clipped.map((row, t) => {
      const one = clipped[Math.max(t - 1, 0)], two = clipped[t === 0 ? 0 : t === 1 ? 0 : t - 2];
      let total = 0;
      for (let b = 0; b < N_MEL; b += 1) total += Math.max(row[b] - Math.max(one[b], two[b]), 0);
      return total;
    });
  }

  function median(values) {
    const sorted = Float64Array.from(values).sort();
    return sorted[(sorted.length - 1) >> 1] / 2 + sorted[sorted.length >> 1] / 2;
  }

  /** Frame numbers where something new starts: flux peaks above a moving threshold. */
  function pickOnsets(grid, offset) {
    const flux = spectralFlux(grid), count = flux.length;
    const half = Math.max(1, Math.floor((MEDIAN_SECONDS * SAMPLE_RATE) / HOP) >> 1);
    const gap = Math.max(1, Math.floor((MIN_GAP_SECONDS * SAMPLE_RATE) / HOP));
    const extra = offset === undefined ? THRESHOLD_OFFSET : offset;
    const peaks = [];
    for (let i = 0; i < count; i += 1) {
      const window = [];
      for (let k = i - half; k <= i + half; k += 1) window.push(flux[Math.max(0, Math.min(count - 1, k))]);
      const threshold = median(window) + extra;
      let nearby = 0;
      for (let k = Math.max(0, i - 1); k < Math.min(count, i + 2); k += 1) nearby = Math.max(nearby, flux[k]);
      if (flux[i] < threshold || flux[i] < nearby) continue;
      if (peaks.length && i - peaks[peaks.length - 1] < gap) {
        if (flux[i] > flux[peaks[peaks.length - 1]]) peaks[peaks.length - 1] = i;
        continue;
      }
      peaks.push(i);
    }
    return peaks;
  }

  /** Where the sound just got louder: each band's rise over the louder of the two frames before. */
  function changeGrid(grid) {
    const clipped = grid.map((row) => row.map((v) => Math.max(v, FLOOR_DB)));
    return clipped.map((row, t) => {
      const one = clipped[Math.max(t - 1, 0)], two = clipped[t < 2 ? 0 : t - 2];
      return row.map((v, b) => Math.max(v - Math.max(one[b], two[b]), 0));
    });
  }

  /**
   * One network input: two 32 x 28 pictures, values 0 to 1. First the sound itself, scaled to the
   * patch's own loudest point; then how much each band just rose, in fixed decibels.
   */
  function patchAt(grid, onsetFrame, change) {
    const rises = change || changeGrid(grid);
    const size = N_MEL * PATCH_FRAMES, start = onsetFrame - PRE_FRAMES;
    const raw = new Float64Array(size).fill(FLOOR_DB - RANGE_DB), rise = new Float64Array(size);
    let peak = FLOOR_DB;
    for (let f = 0; f < PATCH_FRAMES; f += 1) {
      const source = start + f;
      if (source < 0 || source >= grid.length) continue;
      for (let b = 0; b < N_MEL; b += 1) { raw[b * PATCH_FRAMES + f] = grid[source][b]; rise[b * PATCH_FRAMES + f] = rises[source][b]; }
    }
    for (let i = 0; i < size; i += 1) peak = Math.max(peak, raw[i]);
    const out = new Float64Array(2 * size);
    for (let i = 0; i < size; i += 1) {
      out[i] = Math.min(1, Math.max(0, (raw[i] - peak) / RANGE_DB + 1));
      out[size + i] = Math.min(1, Math.max(0, rise[i] / FLUX_RANGE_DB));
    }
    return out;
  }

  /**
   * Change the sample rate exactly as src/atlas_model_lab/hearing/data.py does: low-pass with a
   * 129-tap Hann-windowed sinc (cutoff 0.45 of the target rate) when going down, then linear
   * interpolation. Using the same filter in the browser as in Python means the network hears the
   * same picture of a file either way, whatever resampler the browser's own decoder would use.
   */
  function resample(samples, rate, target) {
    const goal = target || SAMPLE_RATE;
    if (rate === goal) return samples;
    const length = samples.length, half = 64;
    let kernel = null;
    if (rate > goal) {
      const cutoff = (0.45 * goal) / rate, taps = 2 * half + 1;
      kernel = new Float64Array(taps);
      let sum = 0;
      for (let i = 0; i < taps; i += 1) {
        const k = i - half, x = 2 * cutoff * k;
        const sinc = x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x);
        kernel[i] = sinc * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (taps - 1)));
        sum += kernel[i];
      }
      for (let i = 0; i < taps; i += 1) kernel[i] /= sum;
    }
    const filtered = (index) => {
      if (!kernel) return samples[index];
      let total = 0;
      for (let i = 0; i < kernel.length; i += 1) {
        const source = index + i - half;
        if (source >= 0 && source < length) total += kernel[i] * samples[source];
      }
      return total;
    };
    const count = Math.floor((length * goal) / rate), out = new Float32Array(count);
    for (let n = 0; n < count; n += 1) {
      const position = (n * rate) / goal, low = Math.floor(position), weight = position - low;
      const a = filtered(Math.min(low, length - 1)), b = weight === 0 ? a : filtered(Math.min(low + 1, length - 1));
      out[n] = a + (b - a) * weight;
    }
    return out;
  }

  function decodeBase64Float32(text) {
    const binary = atob(text), bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
    return new Float32Array(bytes.buffer);
  }

  function unpack(block, sizes) {
    const layerSizes = sizes || SIZES, layers = [];
    let offset = 0;
    for (let layer = 0; layer < layerSizes.length - 1; layer += 1) {
      const inputs = layerSizes[layer], outputs = layerSizes[layer + 1];
      const weights = block.subarray(offset, offset + inputs * outputs); offset += inputs * outputs;
      const bias = block.subarray(offset, offset + outputs); offset += outputs;
      layers.push({ inputs, outputs, weights, bias });
    }
    return layers;
  }

  /** Every layer's values for one patch: input, two ReLU layers, then three sigmoid outputs. */
  function trace(layers, patch) {
    const values = [patch];
    let current = patch;
    layers.forEach((layer, index) => {
      const next = new Float64Array(layer.outputs);
      for (let o = 0; o < layer.outputs; o += 1) next[o] = layer.bias[o];
      for (let i = 0; i < layer.inputs; i += 1) {
        const x = current[i];
        if (x === 0) continue;
        const base = i * layer.outputs;
        for (let o = 0; o < layer.outputs; o += 1) next[o] += x * layer.weights[base + o];
      }
      const last = index === layers.length - 1;
      for (let o = 0; o < layer.outputs; o += 1) {
        next[o] = last ? 1 / (1 + Math.exp(-Math.max(-60, Math.min(60, next[o])))) : Math.max(0, next[o]);
      }
      values.push(next);
      current = next;
    });
    return values;
  }

  /** Listen to a whole recording: every onset, with the picture and the network's three numbers. */
  function listen(layers, samples) {
    const grid = logMel(samples), rises = changeGrid(grid);
    return pickOnsets(grid).map((frame) => {
      const patch = patchAt(grid, frame, rises);
      const values = trace(layers, patch);
      return { frame, time: (frame * HOP) / SAMPLE_RATE, patch, values, probabilities: Array.from(values[values.length - 1]) };
    });
  }

  const api = { SAMPLE_RATE, N_FFT, HOP, N_MEL, PATCH_FRAMES, SIZES, DRUMS, decodeBase64Float32, resample, unpack, logMel, spectralFlux, pickOnsets, changeGrid, patchAt, trace, listen };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.HearingEngine = api;
}(typeof self !== "undefined" ? self : this));
