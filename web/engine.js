/*
 * Atlas Model Lab, browser engine for the Stage 4 digit network.
 * Plain JavaScript, no dependencies. The same arithmetic as src/atlas_model_lab/mnist.py:
 * Dense + ReLU, Dense + ReLU, Dense, softmax. Weights arrive as one float32 block in the order
 * w0, b0, w1, b1, w2, b2 (weights row-major, shape inputs x outputs).
 */
(function (root) {
  "use strict";

  const SIZES = [784, 128, 64, 10];

  function decodeBase64Float32(text) {
    const binary = atob(text);
    const bytes = new Uint8Array(binary.length);
    for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
    return new Float32Array(bytes.buffer);
  }

  function unpack(block, sizes) {
    const layerSizes = sizes || SIZES;
    const layers = [];
    let offset = 0;
    for (let layer = 0; layer < layerSizes.length - 1; layer += 1) {
      const inputs = layerSizes[layer];
      const outputs = layerSizes[layer + 1];
      const weights = block.subarray(offset, offset + inputs * outputs);
      offset += inputs * outputs;
      const bias = block.subarray(offset, offset + outputs);
      offset += outputs;
      layers.push({ inputs, outputs, weights, bias });
    }
    if (offset !== block.length) throw new Error("weight block has the wrong length");
    return { sizes: layerSizes, layers };
  }

  function dense(layer, values, relu) {
    const out = new Float64Array(layer.outputs);
    for (let j = 0; j < layer.outputs; j += 1) out[j] = layer.bias[j];
    for (let i = 0; i < layer.inputs; i += 1) {
      const value = values[i];
      if (value === 0) continue;
      const base = i * layer.outputs;
      for (let j = 0; j < layer.outputs; j += 1) out[j] += value * layer.weights[base + j];
    }
    if (relu) for (let j = 0; j < layer.outputs; j += 1) if (out[j] < 0) out[j] = 0;
    return out;
  }

  function softmax(logits) {
    let maximum = -Infinity;
    for (const value of logits) if (value > maximum) maximum = value;
    const probabilities = new Float64Array(logits.length);
    let total = 0;
    for (let index = 0; index < logits.length; index += 1) {
      probabilities[index] = Math.exp(logits[index] - maximum);
      total += probabilities[index];
    }
    for (let index = 0; index < logits.length; index += 1) probabilities[index] /= total;
    return probabilities;
  }

  /** Run the network and keep every layer's real values. */
  function forward(net, pixels) {
    const input = Float64Array.from(pixels);
    const hidden1 = dense(net.layers[0], input, true);
    const hidden2 = dense(net.layers[1], hidden1, true);
    const logits = dense(net.layers[2], hidden2, false);
    const probabilities = softmax(logits);
    let best = 0;
    for (let index = 1; index < probabilities.length; index += 1) {
      if (probabilities[index] > probabilities[best]) best = index;
    }
    return { input, hidden1, hidden2, logits, probabilities, prediction: best };
  }

  /**
   * The strongest real contributions from one layer into the next: activation x weight, which
   * is what each source adds to (or takes from) a target's pre-activation. Returns at most
   * `count` entries sorted by size, each { from, to, value }.
   */
  function strongestContributions(layer, activations, count) {
    const outputs = layer.outputs;
    let maximum = 0;
    for (let i = 0; i < layer.inputs; i += 1) {
      const a = activations[i];
      if (a === 0) continue;
      const base = i * outputs;
      for (let j = 0; j < outputs; j += 1) {
        const magnitude = Math.abs(a * layer.weights[base + j]);
        if (magnitude > maximum) maximum = magnitude;
      }
    }
    if (maximum === 0) return [];
    const bins = 512;
    const histogram = new Uint32Array(bins);
    const binOf = (magnitude) => Math.min(bins - 1, Math.floor((magnitude / maximum) * bins));
    for (let i = 0; i < layer.inputs; i += 1) {
      const a = activations[i];
      if (a === 0) continue;
      const base = i * outputs;
      for (let j = 0; j < outputs; j += 1) histogram[binOf(Math.abs(a * layer.weights[base + j]))] += 1;
    }
    let cumulative = 0;
    let cut = bins - 1;
    for (; cut > 0; cut -= 1) {
      cumulative += histogram[cut];
      if (cumulative >= count) break;
    }
    const picked = [];
    for (let i = 0; i < layer.inputs; i += 1) {
      const a = activations[i];
      if (a === 0) continue;
      const base = i * outputs;
      for (let j = 0; j < outputs; j += 1) {
        const value = a * layer.weights[base + j];
        if (binOf(Math.abs(value)) >= cut) picked.push({ from: i, to: j, value });
      }
    }
    picked.sort((x, y) => Math.abs(y.value) - Math.abs(x.value));
    return picked.slice(0, count);
  }

  /**
   * Turn a drawing into the network's input the way MNIST digits were made: crop to the ink,
   * fit it inside 20 x 20 keeping its shape, then centre it by centre of mass in 28 x 28.
   * `gray` holds `width * height` values in 0..1 (1 is ink). Returns 784 values in 0..1,
   * or null when there is no ink.
   */
  function normaliseDrawing(gray, width, height) {
    const threshold = 0.04;
    let x0 = width;
    let x1 = -1;
    let y0 = height;
    let y1 = -1;
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        if (gray[y * width + x] > threshold) {
          if (x < x0) x0 = x;
          if (x > x1) x1 = x;
          if (y < y0) y0 = y;
          if (y > y1) y1 = y;
        }
      }
    }
    if (x1 < 0) return null;
    const boxWidth = x1 - x0 + 1;
    const boxHeight = y1 - y0 + 1;
    const scale = 20 / Math.max(boxWidth, boxHeight);
    const targetWidth = Math.max(1, Math.round(boxWidth * scale));
    const targetHeight = Math.max(1, Math.round(boxHeight * scale));

    const small = new Float64Array(targetWidth * targetHeight);
    for (let ty = 0; ty < targetHeight; ty += 1) {
      const sy0 = y0 + (ty * boxHeight) / targetHeight;
      const sy1 = y0 + ((ty + 1) * boxHeight) / targetHeight;
      for (let tx = 0; tx < targetWidth; tx += 1) {
        const sx0 = x0 + (tx * boxWidth) / targetWidth;
        const sx1 = x0 + ((tx + 1) * boxWidth) / targetWidth;
        let total = 0;
        let weight = 0;
        for (let sy = Math.floor(sy0); sy < Math.ceil(sy1); sy += 1) {
          const wy = Math.min(sy + 1, sy1) - Math.max(sy, sy0);
          for (let sx = Math.floor(sx0); sx < Math.ceil(sx1); sx += 1) {
            const wx = Math.min(sx + 1, sx1) - Math.max(sx, sx0);
            const w = wx * wy;
            total += w * gray[sy * width + sx];
            weight += w;
          }
        }
        small[ty * targetWidth + tx] = weight > 0 ? total / weight : 0;
      }
    }

    let mass = 0;
    let cx = 0;
    let cy = 0;
    for (let ty = 0; ty < targetHeight; ty += 1) {
      for (let tx = 0; tx < targetWidth; tx += 1) {
        const value = small[ty * targetWidth + tx];
        mass += value;
        cx += value * tx;
        cy += value * ty;
      }
    }
    if (mass === 0) return null;
    cx /= mass;
    cy /= mass;
    const shiftX = Math.round(13.5 - cx);
    const shiftY = Math.round(13.5 - cy);
    const out = new Float64Array(784);
    for (let ty = 0; ty < targetHeight; ty += 1) {
      for (let tx = 0; tx < targetWidth; tx += 1) {
        const x = tx + shiftX;
        const y = ty + shiftY;
        if (x >= 0 && x < 28 && y >= 0 && y < 28) {
          out[y * 28 + x] = Math.min(1, small[ty * targetWidth + tx]);
        }
      }
    }
    return out;
  }

  const api = {
    SIZES,
    decodeBase64Float32,
    unpack,
    forward,
    softmax,
    strongestContributions,
    normaliseDrawing,
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.DigitNet = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
