/*
 * Atlas Model Lab, browser engine for the tiny character-level GPT.
 * Plain JavaScript, no dependencies. The same arithmetic as src/atlas_model_lab/tiny_gpt.py:
 * token + position embeddings, pre-norm blocks (layer norm, causal multi-head attention,
 * GELU feed-forward), a final layer norm and a tied output head.
 *
 * Weights arrive as one float16 block per checkpoint, in the order given by `paramOrder`.
 */
(function (root) {
  "use strict";

  const GELU_C = Math.sqrt(2 / Math.PI);

  function paramOrder(config) {
    const names = [
      ["tok_emb", [config.vocab_size, config.d_model]],
      ["pos_emb", [config.context, config.d_model]],
      ["lnf_g", [config.d_model]],
      ["lnf_b", [config.d_model]],
    ];
    const d = config.d_model;
    for (let i = 0; i < config.n_layers; i += 1) {
      names.push([`b${i}.ln1_g`, [d]], [`b${i}.ln1_b`, [d]]);
      names.push([`b${i}.wqkv`, [d, 3 * d]], [`b${i}.bqkv`, [3 * d]]);
      names.push([`b${i}.wo`, [d, d]], [`b${i}.bo`, [d]]);
      names.push([`b${i}.ln2_g`, [d]], [`b${i}.ln2_b`, [d]]);
      names.push([`b${i}.w1`, [d, config.d_ff]], [`b${i}.c1`, [config.d_ff]]);
      names.push([`b${i}.w2`, [config.d_ff, d]], [`b${i}.c2`, [d]]);
    }
    return names;
  }

  function halfToFloat(h) {
    const sign = h & 0x8000 ? -1 : 1;
    const exponent = (h >> 10) & 0x1f;
    const fraction = h & 0x3ff;
    if (exponent === 0) return sign * 5.960464477539063e-8 * fraction;
    if (exponent === 31) return fraction ? NaN : sign * Infinity;
    return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024);
  }

  function decodeFloat16Base64(text) {
    const binary = atob(text);
    const count = binary.length / 2;
    const out = new Float32Array(count);
    for (let i = 0; i < count; i += 1) {
      out[i] = halfToFloat(binary.charCodeAt(2 * i) | (binary.charCodeAt(2 * i + 1) << 8));
    }
    return out;
  }

  /** Split one decoded block into named arrays. */
  function unpack(config, block) {
    const params = {};
    let offset = 0;
    for (const [name, shape] of paramOrder(config)) {
      const size = shape.reduce((a, b) => a * b, 1);
      params[name] = block.subarray(offset, offset + size);
      offset += size;
    }
    if (offset !== block.length) throw new Error("weight block has the wrong length");
    return params;
  }

  function layerNorm(x, rows, d, gain, bias) {
    const out = new Float32Array(rows * d);
    for (let r = 0; r < rows; r += 1) {
      const base = r * d;
      let mean = 0;
      for (let j = 0; j < d; j += 1) mean += x[base + j];
      mean /= d;
      let variance = 0;
      for (let j = 0; j < d; j += 1) variance += (x[base + j] - mean) ** 2;
      const inv = 1 / Math.sqrt(variance / d + 1e-5);
      for (let j = 0; j < d; j += 1) out[base + j] = (x[base + j] - mean) * inv * gain[j] + bias[j];
    }
    return out;
  }

  /** out (rows x cols) = x (rows x inner) @ w (inner x cols) + bias */
  function affine(x, rows, inner, w, cols, bias) {
    const out = new Float32Array(rows * cols);
    for (let r = 0; r < rows; r += 1) {
      const o = r * cols;
      for (let j = 0; j < cols; j += 1) out[o + j] = bias ? bias[j] : 0;
      for (let k = 0; k < inner; k += 1) {
        const v = x[r * inner + k];
        const wb = k * cols;
        for (let j = 0; j < cols; j += 1) out[o + j] += v * w[wb + j];
      }
    }
    return out;
  }

  function gelu(x) {
    return 0.5 * x * (1 + Math.tanh(GELU_C * (x + 0.044715 * x * x * x)));
  }

  function softmaxInPlace(values, length) {
    let maximum = -Infinity;
    for (let i = 0; i < length; i += 1) if (values[i] > maximum) maximum = values[i];
    let total = 0;
    for (let i = 0; i < length; i += 1) {
      values[i] = Math.exp(values[i] - maximum);
      total += values[i];
    }
    for (let i = 0; i < length; i += 1) values[i] /= total;
  }

  /**
   * Run the model on `ids` (at most `config.context` of them) and return the next-character
   * logits and probabilities, plus the attention the LAST position pays to every position,
   * as attention[layer][head] = Float32Array(ids.length).
   */
  function forward(config, params, ids) {
    const T = ids.length;
    const d = config.d_model;
    const H = config.n_heads;
    const hd = d / H;
    if (T < 1 || T > config.context) throw new Error("sequence length out of range");
    let x = new Float32Array(T * d);
    for (let t = 0; t < T; t += 1) {
      for (let j = 0; j < d; j += 1) {
        x[t * d + j] = params.tok_emb[ids[t] * d + j] + params.pos_emb[t * d + j];
      }
    }
    const attention = [];
    const scale = 1 / Math.sqrt(hd);
    for (let i = 0; i < config.n_layers; i += 1) {
      const h1 = layerNorm(x, T, d, params[`b${i}.ln1_g`], params[`b${i}.ln1_b`]);
      const qkv = affine(h1, T, d, params[`b${i}.wqkv`], 3 * d, params[`b${i}.bqkv`]);
      const ctx = new Float32Array(T * d);
      const heads = [];
      const row = new Float32Array(T);
      for (let h = 0; h < H; h += 1) {
        let last = null;
        for (let t = 0; t < T; t += 1) {
          for (let s = 0; s <= t; s += 1) {
            let dot = 0;
            for (let j = 0; j < hd; j += 1) {
              dot += qkv[t * 3 * d + h * hd + j] * qkv[s * 3 * d + d + h * hd + j];
            }
            row[s] = dot * scale;
          }
          softmaxInPlace(row, t + 1);
          for (let s = 0; s <= t; s += 1) {
            const a = row[s];
            for (let j = 0; j < hd; j += 1) {
              ctx[t * d + h * hd + j] += a * qkv[s * 3 * d + 2 * d + h * hd + j];
            }
          }
          if (t === T - 1) last = Float32Array.from(row.subarray(0, T));
        }
        heads.push(last);
      }
      attention.push(heads);
      const attOut = affine(ctx, T, d, params[`b${i}.wo`], d, params[`b${i}.bo`]);
      for (let k = 0; k < x.length; k += 1) x[k] += attOut[k];
      const h2 = layerNorm(x, T, d, params[`b${i}.ln2_g`], params[`b${i}.ln2_b`]);
      const pre = affine(h2, T, d, params[`b${i}.w1`], config.d_ff, params[`b${i}.c1`]);
      for (let k = 0; k < pre.length; k += 1) pre[k] = gelu(pre[k]);
      const ff = affine(pre, T, config.d_ff, params[`b${i}.w2`], d, params[`b${i}.c2`]);
      for (let k = 0; k < x.length; k += 1) x[k] += ff[k];
    }
    const hf = layerNorm(x.subarray((T - 1) * d), 1, d, params.lnf_g, params.lnf_b);
    const V = config.vocab_size;
    const logits = new Float32Array(V);
    for (let v = 0; v < V; v += 1) {
      let dot = 0;
      for (let j = 0; j < d; j += 1) dot += hf[j] * params.tok_emb[v * d + j];
      logits[v] = dot;
    }
    return { logits, attention };
  }

  /** Probabilities at a temperature (1 is the model's own belief). */
  function probabilities(logits, temperature) {
    const p = Float64Array.from(logits, (v) => v / temperature);
    softmaxInPlace(p, p.length);
    return p;
  }

  /** The `count` most likely next characters, each { id, p }. */
  function topGuesses(p, count) {
    const order = Array.from(p.keys()).sort((a, b) => p[b] - p[a]);
    return order.slice(0, count).map((id) => ({ id, p: p[id] }));
  }

  function sample(p, random) {
    let r = random();
    for (let i = 0; i < p.length; i += 1) {
      r -= p[i];
      if (r <= 0) return i;
    }
    return p.length - 1;
  }

  const api = { paramOrder, decodeFloat16Base64, unpack, forward, probabilities, topGuesses, sample };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.TinyGPT = api;
})(typeof self !== "undefined" ? self : this);
