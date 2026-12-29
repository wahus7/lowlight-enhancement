function enhancementWorkerMain() {
/* Low-light image enhancement Web Worker
 * Faithful browser port of the new project version's lowlight_core.py:
 *   - gamma
 *   - he (histogram equalization on luma, color-ratio preserving)
 *   - clahe (8x8 tiled adaptive histogram equalization on luma)
 *   - retinex_smooth (gaussian illumination, no denoise)
 *   - retinex_guided (guided-filter illumination, no denoise)
 *   - zerodcepp (official pretrained Zero-DCE++, pure JavaScript inference)
 *   - ours (guided-filter illumination + dark-weighted NLM + adaptive post NLM)
 *   - synthesize (I = R * L + noise for daytime photos)
 */

"use strict";

function clamp01(v) {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function rgbaToFloatRGB(rgba, w, h) {
  const n = w * h;
  const r = new Float32Array(n);
  const g = new Float32Array(n);
  const b = new Float32Array(n);
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    r[i] = rgba[j] / 255;
    g[i] = rgba[j + 1] / 255;
    b[i] = rgba[j + 2] / 255;
  }
  return { r, g, b, w, h };
}

function floatRGBToRGBA(img) {
  const n = img.w * img.h;
  const out = new Uint8ClampedArray(n * 4);
  const { r, g, b } = img;
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    out[j] = Math.round(clamp01(r[i]) * 255);
    out[j + 1] = Math.round(clamp01(g[i]) * 255);
    out[j + 2] = Math.round(clamp01(b[i]) * 255);
    out[j + 3] = 255;
  }
  return out;
}

function computeLuma(img) {
  const n = img.w * img.h;
  const y = new Float32Array(n);
  const { r, g, b } = img;
  for (let i = 0; i < n; i++) {
    y[i] = r[i] * 0.299 + g[i] * 0.587 + b[i] * 0.114;
  }
  return y;
}

function maxRGB(img) {
  const n = img.w * img.h;
  const out = new Float32Array(n);
  const { r, g, b } = img;
  for (let i = 0; i < n; i++) {
    let m = r[i];
    if (g[i] > m) m = g[i];
    if (b[i] > m) m = b[i];
    out[i] = m;
  }
  return out;
}

function reflectIndex(i, len) {
  if (len <= 1) return 0;
  while (i < 0 || i >= len) {
    if (i < 0) i = -i - 1;
    if (i >= len) i = 2 * len - i - 1;
  }
  return i;
}

// Separable box filter with reflect boundary (matches scipy uniform_filter mode='reflect')
function boxFilter(src, w, h, radius) {
  const r = Math.max(0, Math.round(radius));
  if (r === 0) return new Float32Array(src);
  const win = 2 * r + 1;
  const inv = 1 / win;
  const tmp = new Float32Array(w * h);
  const dst = new Float32Array(w * h);

  for (let y = 0; y < h; y++) {
    const row = y * w;
    let sum = 0;
    for (let k = -r; k <= r; k++) {
      sum += src[row + reflectIndex(k, w)];
    }
    tmp[row] = sum * inv;
    for (let x = 1; x < w; x++) {
      const addIdx = reflectIndex(x + r, w);
      const subIdx = reflectIndex(x - r - 1, w);
      sum += src[row + addIdx] - src[row + subIdx];
      tmp[row + x] = sum * inv;
    }
  }

  for (let x = 0; x < w; x++) {
    let sum = 0;
    for (let k = -r; k <= r; k++) {
      sum += tmp[reflectIndex(k, h) * w + x];
    }
    dst[x] = sum * inv;
    for (let y = 1; y < h; y++) {
      const addIdx = reflectIndex(y + r, h);
      const subIdx = reflectIndex(y - r - 1, h);
      sum += tmp[addIdx * w + x] - tmp[subIdx * w + x];
      dst[y * w + x] = sum * inv;
    }
  }
  return dst;
}

// Separable Gaussian filter with reflect boundary
function gaussianFilter(src, w, h, sigma) {
  if (sigma <= 0.05) return new Float32Array(src);
  const r = Math.max(1, Math.ceil(sigma * 3));
  const size = 2 * r + 1;
  const kernel = new Float32Array(size);
  const s2 = 2 * sigma * sigma;
  let ksum = 0;
  for (let i = -r; i <= r; i++) {
    const v = Math.exp(-(i * i) / s2);
    kernel[i + r] = v;
    ksum += v;
  }
  for (let i = 0; i < size; i++) kernel[i] /= ksum;

  const tmp = new Float32Array(w * h);
  const dst = new Float32Array(w * h);

  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let k = -r; k <= r; k++) {
        acc += src[row + reflectIndex(x + k, w)] * kernel[k + r];
      }
      tmp[row + x] = acc;
    }
  }

  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let k = -r; k <= r; k++) {
        acc += tmp[reflectIndex(y + k, h) * w + x] * kernel[k + r];
      }
      dst[row + x] = acc;
    }
  }
  return dst;
}

function guidedFilter(guide, src, w, h, r, eps) {
  const n = w * h;
  const meanI = boxFilter(guide, w, h, r);
  const meanP = boxFilter(src, w, h, r);

  const ii = new Float32Array(n);
  const ip = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    ii[i] = guide[i] * guide[i];
    ip[i] = guide[i] * src[i];
  }
  const corrI = boxFilter(ii, w, h, r);
  const corrIP = boxFilter(ip, w, h, r);

  const a = new Float32Array(n);
  const b = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const varI = corrI[i] - meanI[i] * meanI[i];
    const covIP = corrIP[i] - meanI[i] * meanP[i];
    const ai = covIP / (varI + eps);
    a[i] = ai;
    b[i] = meanP[i] - ai * meanI[i];
  }
  const meanA = boxFilter(a, w, h, r);
  const meanB = boxFilter(b, w, h, r);

  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = meanA[i] * guide[i] + meanB[i];
  }
  return out;
}

// Fast Non-Local Means using shift + box filter (equivalent to skimage fast_mode=True)
function denoiseNLM(img, hParam, patchRadius = 2, searchRadius = 5) {
  const { r, g, b, w, h } = img;
  const n = w * h;
  const outR = new Float32Array(n);
  const outG = new Float32Array(n);
  const outB = new Float32Array(n);
  const wSum = new Float32Array(n);

  const h2 = Math.max(hParam * hParam, 1e-6);
  const diff = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    outR[i] = r[i];
    outG[i] = g[i];
    outB[i] = b[i];
    wSum[i] = 1.0;
  }

  for (let dy = -searchRadius; dy <= searchRadius; dy++) {
    for (let dx = -searchRadius; dx <= searchRadius; dx++) {
      if (dx === 0 && dy === 0) continue;
      if (dy < 0 || (dy === 0 && dx < 0)) continue;

      for (let y = 0; y < h; y++) {
        const y2 = reflectIndex(y + dy, h);
        const row1 = y * w;
        const row2 = y2 * w;
        for (let x = 0; x < w; x++) {
          const x2 = reflectIndex(x + dx, w);
          const i1 = row1 + x;
          const i2 = row2 + x2;
          const dr = r[i1] - r[i2];
          const dg = g[i1] - g[i2];
          const db = b[i1] - b[i2];
          diff[i1] = (dr * dr + dg * dg + db * db) / 3.0;
        }
      }

      const patchDist = boxFilter(diff, w, h, patchRadius);

      for (let y = 0; y < h; y++) {
        const y2 = reflectIndex(y + dy, h);
        const row1 = y * w;
        const row2 = y2 * w;
        for (let x = 0; x < w; x++) {
          const x2 = reflectIndex(x + dx, w);
          const i1 = row1 + x;
          const i2 = row2 + x2;
          const wt = Math.exp(-patchDist[i1] / h2);
          outR[i1] += wt * r[i2];
          outG[i1] += wt * g[i2];
          outB[i1] += wt * b[i2];
          wSum[i1] += wt;

          if (y + dy >= 0 && y + dy < h && x + dx >= 0 && x + dx < w) {
            outR[i2] += wt * r[i1];
            outG[i2] += wt * g[i1];
            outB[i2] += wt * b[i1];
            wSum[i2] += wt;
          }
        }
      }
    }
  }

  for (let i = 0; i < n; i++) {
    const inv = 1 / wSum[i];
    outR[i] = clamp01(outR[i] * inv);
    outG[i] = clamp01(outG[i] * inv);
    outB[i] = clamp01(outB[i] * inv);
  }
  return { r: outR, g: outG, b: outB, w, h };
}

function downsample2x(img) {
  const nw = Math.ceil(img.w / 2);
  const nh = Math.ceil(img.h / 2);
  const r = new Float32Array(nw * nh);
  const g = new Float32Array(nw * nh);
  const b = new Float32Array(nw * nh);
  for (let y = 0; y < nh; y++) {
    const sy = Math.min(y * 2, img.h - 1);
    for (let x = 0; x < nw; x++) {
      const sx = Math.min(x * 2, img.w - 1);
      const si = sy * img.w + sx;
      const di = y * nw + x;
      r[di] = clamp01(img.r[si]);
      g[di] = clamp01(img.g[si]);
      b[di] = clamp01(img.b[si]);
    }
  }
  return { r, g, b, w: nw, h: nh };
}

function upsampleBilinear(small, targetW, targetH) {
  const r = new Float32Array(targetW * targetH);
  const g = new Float32Array(targetW * targetH);
  const b = new Float32Array(targetW * targetH);
  const sw = small.w;
  const sh = small.h;
  const scaleX = sw / targetW;
  const scaleY = sh / targetH;
  for (let y = 0; y < targetH; y++) {
    const fy = Math.min(sh - 1, Math.max(0, (y + 0.5) * scaleY - 0.5));
    const y0 = Math.floor(fy);
    const y1 = Math.min(sh - 1, y0 + 1);
    const ty = fy - y0;
    for (let x = 0; x < targetW; x++) {
      const fx = Math.min(sw - 1, Math.max(0, (x + 0.5) * scaleX - 0.5));
      const x0 = Math.floor(fx);
      const x1 = Math.min(sw - 1, x0 + 1);
      const tx = fx - x0;

      const i00 = y0 * sw + x0;
      const i10 = y0 * sw + x1;
      const i01 = y1 * sw + x0;
      const i11 = y1 * sw + x1;

      const w00 = (1 - tx) * (1 - ty);
      const w10 = tx * (1 - ty);
      const w01 = (1 - tx) * ty;
      const w11 = tx * ty;

      const di = y * targetW + x;
      r[di] = small.r[i00] * w00 + small.r[i10] * w10 + small.r[i01] * w01 + small.r[i11] * w11;
      g[di] = small.g[i00] * w00 + small.g[i10] * w10 + small.g[i01] * w01 + small.g[i11] * w11;
      b[di] = small.b[i00] * w00 + small.b[i10] * w10 + small.b[i01] * w01 + small.b[i11] * w11;
    }
  }
  return { r, g, b, w: targetW, h: targetH };
}

// ---------------------------------------------------------------- Methods

function enhanceGamma(img, gamma = 0.45) {
  const n = img.w * img.h;
  const r = new Float32Array(n);
  const g = new Float32Array(n);
  const b = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    r[i] = Math.pow(clamp01(img.r[i]), gamma);
    g[i] = Math.pow(clamp01(img.g[i]), gamma);
    b[i] = Math.pow(clamp01(img.b[i]), gamma);
  }
  return { r, g, b, w: img.w, h: img.h };
}

function enhanceHE(img) {
  const n = img.w * img.h;
  const y = computeLuma(img);
  const bins = 256;
  const hist = new Uint32Array(bins);
  for (let i = 0; i < n; i++) {
    const idx = Math.min(255, Math.max(0, Math.floor(y[i] * 255 + 0.5)));
    hist[idx]++;
  }
  const cdf = new Float32Array(bins);
  let acc = 0;
  let cdfMin = -1;
  for (let i = 0; i < bins; i++) {
    acc += hist[i];
    if (acc > 0 && cdfMin < 0) cdfMin = acc;
    cdf[i] = acc;
  }
  const denom = Math.max(1, n - cdfMin);
  for (let i = 0; i < bins; i++) {
    cdf[i] = Math.max(0, (cdf[i] - cdfMin) / denom);
  }

  const r = new Float32Array(n);
  const g = new Float32Array(n);
  const b = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const idx = Math.min(255, Math.max(0, Math.floor(y[i] * 255 + 0.5)));
    const yEq = cdf[idx];
    const scale = (yEq + 1e-4) / (y[i] + 1e-4);
    r[i] = clamp01(img.r[i] * scale);
    g[i] = clamp01(img.g[i] * scale);
    b[i] = clamp01(img.b[i] * scale);
  }
  return { r, g, b, w: img.w, h: img.h };
}

function enhanceCLAHE(img, clipLimit = 0.01, tilesX = 8, tilesY = 8) {
  const { w, h } = img;
  const n = w * h;
  const y = computeLuma(img);
  const bins = 256;
  const cdfs = new Array(tilesY * tilesX);

  for (let ty = 0; ty < tilesY; ty++) {
    const yStart = Math.floor((ty * h) / tilesY);
    const yEnd = Math.floor(((ty + 1) * h) / tilesY);
    for (let tx = 0; tx < tilesX; tx++) {
      const xStart = Math.floor((tx * w) / tilesX);
      const xEnd = Math.floor(((tx + 1) * w) / tilesX);
      const hist = new Float32Array(bins);
      let count = 0;
      for (let py = yStart; py < yEnd; py++) {
        const row = py * w;
        for (let px = xStart; px < xEnd; px++) {
          const idx = Math.min(255, Math.max(0, Math.floor(y[row + px] * 255 + 0.5)));
          hist[idx]++;
          count++;
        }
      }
      const limit = Math.max(1, clipLimit * count);
      let excess = 0;
      for (let i = 0; i < bins; i++) {
        if (hist[i] > limit) {
          excess += hist[i] - limit;
          hist[i] = limit;
        }
      }
      const redist = excess / bins;
      for (let i = 0; i < bins; i++) hist[i] += redist;

      const cdf = new Float32Array(bins);
      let acc = 0;
      for (let i = 0; i < bins; i++) {
        acc += hist[i];
        cdf[i] = acc / Math.max(1, count);
      }
      cdfs[ty * tilesX + tx] = cdf;
    }
  }

  const r = new Float32Array(n);
  const g = new Float32Array(n);
  const b = new Float32Array(n);

  for (let py = 0; py < h; py++) {
    const gy = ((py + 0.5) / h) * tilesY - 0.5;
    const ty0 = Math.max(0, Math.min(tilesY - 1, Math.floor(gy)));
    const ty1 = Math.max(0, Math.min(tilesY - 1, ty0 + 1));
    const wy = Math.max(0, Math.min(1, gy - ty0));
    const row = py * w;

    for (let px = 0; px < w; px++) {
      const gx = ((px + 0.5) / w) * tilesX - 0.5;
      const tx0 = Math.max(0, Math.min(tilesX - 1, Math.floor(gx)));
      const tx1 = Math.max(0, Math.min(tilesX - 1, tx0 + 1));
      const wx = Math.max(0, Math.min(1, gx - tx0));

      const i = row + px;
      const bin = Math.min(255, Math.max(0, Math.floor(y[i] * 255 + 0.5)));

      const c00 = cdfs[ty0 * tilesX + tx0][bin];
      const c10 = cdfs[ty0 * tilesX + tx1][bin];
      const c01 = cdfs[ty1 * tilesX + tx0][bin];
      const c11 = cdfs[ty1 * tilesX + tx1][bin];

      const yEq =
        (c00 * (1 - wx) + c10 * wx) * (1 - wy) +
        (c01 * (1 - wx) + c11 * wx) * wy;
      const scale = (yEq + 1e-4) / (y[i] + 1e-4);
      r[i] = clamp01(img.r[i] * scale);
      g[i] = clamp01(img.g[i] * scale);
      b[i] = clamp01(img.b[i] * scale);
    }
  }
  return { r, g, b, w, h };
}

function estimateIllumination(img, mode, r, eps) {
  const base = maxRGB(img);
  let L;
  if (mode === "guided") {
    const y = computeLuma(img);
    L = guidedFilter(y, base, img.w, img.h, r, eps);
  } else if (mode === "gaussian") {
    L = gaussianFilter(base, img.w, img.h, r);
  } else {
    L = base;
  }
  for (let i = 0; i < L.length; i++) {
    if (L[i] < 1e-4) L[i] = 1e-4;
  }
  return L;
}

function percentile995(r, g, b) {
  const bins = 4096;
  const maxVal = 4.0;
  const hist = new Uint32Array(bins);
  const n = r.length;
  for (let i = 0; i < n; i++) {
    hist[Math.min(bins - 1, Math.max(0, Math.floor((r[i] / maxVal) * (bins - 1))))]++;
    hist[Math.min(bins - 1, Math.max(0, Math.floor((g[i] / maxVal) * (bins - 1))))]++;
    hist[Math.min(bins - 1, Math.max(0, Math.floor((b[i] / maxVal) * (bins - 1))))]++;
  }
  const target = n * 3 * 0.995;
  let acc = 0;
  for (let i = 0; i < bins; i++) {
    acc += hist[i];
    if (acc >= target) {
      return (i / (bins - 1)) * maxVal;
    }
  }
  return 1.0;
}

function enhanceRetinex(img, opts = {}) {
  const {
    mode = "gaussian",
    denoise = false,
    gamma = 0.55,
    r = 15,
    eps = 1e-3,
    denoiseH = 0.06,
    postH = 0.0,
  } = opts;

  const { w, h } = img;
  const n = w * h;
  const L = estimateIllumination(img, mode, r, eps);

  const rr = new Float32Array(n);
  const rg = new Float32Array(n);
  const rb = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const invL = 1 / L[i];
    rr[i] = img.r[i] * invL;
    rg[i] = img.g[i] * invL;
    rb[i] = img.b[i] * invL;
  }

  let R = { r: rr, g: rg, b: rb, w, h };

  if (denoise && denoiseH > 0) {
    const useHalf = Math.min(w, h) > 260;
    const work = useHalf ? downsample2x(R) : R;
    const denSmall = denoiseNLM(work, denoiseH, 2, 5);
    const den = useHalf ? upsampleBilinear(denSmall, w, h) : denSmall;
    for (let i = 0; i < n; i++) {
      const wm = clamp01((0.7 - L[i]) / 0.7);
      const iw = 1 - wm;
      rr[i] = wm * den.r[i] + iw * rr[i];
      rg[i] = wm * den.g[i] + iw * rg[i];
      rb[i] = wm * den.b[i] + iw * rb[i];
    }
  }

  let Lmax = 1e-4;
  for (let i = 0; i < n; i++) {
    if (L[i] > Lmax) Lmax = L[i];
  }

  const outR = new Float32Array(n);
  const outG = new Float32Array(n);
  const outB = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const lOut = Math.pow(L[i] / Lmax, gamma);
    outR[i] = rr[i] * lOut;
    outG[i] = rg[i] * lOut;
    outB[i] = rb[i] * lOut;
  }

  const p995 = percentile995(outR, outG, outB);
  const gain = p995 > 1e-4 ? 0.95 / p995 : 1.0;
  for (let i = 0; i < n; i++) {
    outR[i] = clamp01(outR[i] * gain);
    outG[i] = clamp01(outG[i] * gain);
    outB[i] = clamp01(outB[i] * gain);
  }

  let out = { r: outR, g: outG, b: outB, w, h };

  if (postH > 0.001) {
    const useHalfPost = Math.min(w, h) > 420;
    if (useHalfPost) {
      out = upsampleBilinear(denoiseNLM(downsample2x(out), postH, 2, 4), w, h);
    } else {
      out = denoiseNLM(out, postH, 2, 4);
    }
  }

  return out;
}

// ---------------------------------------------------------------- Zero-DCE++
// Pure JavaScript port of lowlight/src/zerodcepp_numpy.py. The network predicts
// a 3-channel quadratic curve map at 1/12 resolution, then applies it eight times.

let zdppWeightCache = null;

function decodeFloat32Base64(text) {
  const binary = atob(text);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

function getZeroDCEWeights() {
  if (zdppWeightCache) return zdppWeightCache;
  if (typeof ZDPP_WEIGHTS_B64 === "undefined") {
    throw new Error("Zero-DCE++ 权重未加载");
  }
  const weights = {};
  for (const [name, encoded] of Object.entries(ZDPP_WEIGHTS_B64)) {
    weights[name] = decodeFloat32Base64(encoded);
  }
  zdppWeightCache = weights;
  return weights;
}

// Bilinear resize (align_corners=False) for planar (C, H, W) Float32 data.
function zeroDCEBilinear(src, channels, inH, inW, outH, outW) {
  const out = new Float32Array(channels * outH * outW);
  if (inH === outH && inW === outW) {
    out.set(src);
    return out;
  }
  const y0s = new Int32Array(outH);
  const y1s = new Int32Array(outH);
  const tys = new Float32Array(outH);
  const x0s = new Int32Array(outW);
  const x1s = new Int32Array(outW);
  const txs = new Float32Array(outW);
  const scaleY = inH / outH;
  const scaleX = inW / outW;

  for (let y = 0; y < outH; y++) {
    let fy = (y + 0.5) * scaleY - 0.5;
    if (fy < 0) fy = 0;
    else if (fy > inH - 1) fy = inH - 1;
    const y0 = Math.floor(fy);
    y0s[y] = y0;
    y1s[y] = Math.min(y0 + 1, inH - 1);
    tys[y] = fy - y0;
  }
  for (let x = 0; x < outW; x++) {
    let fx = (x + 0.5) * scaleX - 0.5;
    if (fx < 0) fx = 0;
    else if (fx > inW - 1) fx = inW - 1;
    const x0 = Math.floor(fx);
    x0s[x] = x0;
    x1s[x] = Math.min(x0 + 1, inW - 1);
    txs[x] = fx - x0;
  }

  const inPlane = inH * inW;
  const outPlane = outH * outW;
  for (let c = 0; c < channels; c++) {
    const srcBase = c * inPlane;
    const dstBase = c * outPlane;
    for (let y = 0; y < outH; y++) {
      const top = srcBase + y0s[y] * inW;
      const bot = srcBase + y1s[y] * inW;
      const ty = tys[y];
      const row = dstBase + y * outW;
      for (let x = 0; x < outW; x++) {
        const x0 = x0s[x];
        const x1 = x1s[x];
        const tx = txs[x];
        const upper = src[top + x0] * (1 - tx) + src[top + x1] * tx;
        const lower = src[bot + x0] * (1 - tx) + src[bot + x1] * tx;
        out[row + x] = upper * (1 - ty) + lower * ty;
      }
    }
  }
  return out;
}

function zeroDCEConv(input, weights, name, applyRelu) {
  const { data: src, c: inC, h, w } = input;
  const dw = weights[name + ".depth_conv.weight"];
  const db = weights[name + ".depth_conv.bias"];
  const pw = weights[name + ".point_conv.weight"];
  const pb = weights[name + ".point_conv.bias"];
  const n = h * w;
  const outC = pb.length;
  const depth = new Float32Array(inC * n);

  // Depthwise 3x3 convolution, zero padding.
  for (let ch = 0; ch < inC; ch++) {
    const srcBase = ch * n;
    const wBase = ch * 9;
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        let acc = db[ch];
        for (let ky = 0; ky < 3; ky++) {
          const yy = y + ky - 1;
          if (yy < 0 || yy >= h) continue;
          for (let kx = 0; kx < 3; kx++) {
            const xx = x + kx - 1;
            if (xx < 0 || xx >= w) continue;
            acc += src[srcBase + yy * w + xx] * dw[wBase + ky * 3 + kx];
          }
        }
        depth[srcBase + row + x] = acc;
      }
    }
  }

  // Pointwise 1x1 convolution.
  const out = new Float32Array(outC * n);
  for (let k = 0; k < outC; k++) {
    const dstBase = k * n;
    const wBase = k * inC;
    for (let i = 0; i < n; i++) {
      let acc = pb[k];
      for (let ch = 0; ch < inC; ch++) {
        acc += pw[wBase + ch] * depth[ch * n + i];
      }
      out[dstBase + i] = applyRelu && acc < 0 ? 0 : acc;
    }
  }
  return { data: out, c: outC, h, w };
}

function zeroDCEConcat(a, b) {
  const out = new Float32Array((a.c + b.c) * a.h * a.w);
  out.set(a.data, 0);
  out.set(b.data, a.c * a.h * a.w);
  return { data: out, c: a.c + b.c, h: a.h, w: a.w };
}

function enhanceZeroDCE(img) {
  const weights = getZeroDCEWeights();
  const outW = img.w;
  const outH = img.h;
  const factor = 12;
  const H = Math.ceil(outH / factor) * factor;
  const W = Math.ceil(outW / factor) * factor;

  // Edge padding to a multiple of 12, matching zerodcepp_numpy.enhance().
  const channels = [img.r, img.g, img.b];
  const padded = new Float32Array(3 * H * W);
  for (let c = 0; c < 3; c++) {
    const src = channels[c];
    const base = c * H * W;
    for (let y = 0; y < H; y++) {
      const sy = Math.min(y, outH - 1);
      const srcRow = sy * outW;
      const dstRow = base + y * W;
      for (let x = 0; x < W; x++) {
        padded[dstRow + x] = src[srcRow + Math.min(x, outW - 1)];
      }
    }
  }

  const downH = H / factor;
  const downW = W / factor;
  const downData = zeroDCEBilinear(padded, 3, H, W, downH, downW);
  const down = { data: downData, c: 3, h: downH, w: downW };
  const x1 = zeroDCEConv(down, weights, "e_conv1", true);
  const x2 = zeroDCEConv(x1, weights, "e_conv2", true);
  const x3 = zeroDCEConv(x2, weights, "e_conv3", true);
  const x4 = zeroDCEConv(x3, weights, "e_conv4", true);
  const x5 = zeroDCEConv(zeroDCEConcat(x3, x4), weights, "e_conv5", true);
  const x6 = zeroDCEConv(zeroDCEConcat(x2, x5), weights, "e_conv6", true);
  const curve = zeroDCEConv(zeroDCEConcat(x1, x6), weights, "e_conv7", false);
  for (let i = 0; i < curve.data.length; i++) curve.data[i] = Math.tanh(curve.data[i]);

  const up = zeroDCEBilinear(curve.data, 3, downH, downW, H, W);
  const out = new Float32Array(padded);
  // LE(x) = x + alpha * (x^2 - x), repeated eight times with the same curve map.
  for (let iteration = 0; iteration < 8; iteration++) {
    for (let i = 0; i < out.length; i++) {
      const value = out[i];
      out[i] = value + up[i] * (value * value - value);
    }
  }

  const n = outW * outH;
  const r = new Float32Array(n);
  const g = new Float32Array(n);
  const b = new Float32Array(n);
  for (let y = 0; y < outH; y++) {
    for (let x = 0; x < outW; x++) {
      const di = y * outW + x;
      r[di] = clamp01(out[y * W + x]);
      g[di] = clamp01(out[H * W + y * W + x]);
      b[di] = clamp01(out[2 * H * W + y * W + x]);
    }
  }
  return { r, g, b, w: outW, h: outH };
}

// Synthesize low-light degradation (for turning a normal photo into a dark test input)
function synthesizeLowLight(img, seed = 42) {
  let state = seed >>> 0;
  function rand() {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 4294967296;
  }
  function randn() {
    const u1 = Math.max(1e-7, rand());
    const u2 = rand();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }

  const { w, h } = img;
  const n = w * h;
  const gain = 0.35;
  const noise = 0.04;
  const radial = 0.55;
  const gammaDark = 1.6;
  const cast = [0.94, 1.0, 1.14];

  const cy = h * (0.25 + 0.5 * rand());
  const cx = w * (0.25 + 0.5 * rand());
  const d = new Float32Array(n);
  let dMax = 1e-6;
  for (let y = 0; y < h; y++) {
    const dy = (y - cy) / h;
    for (let x = 0; x < w; x++) {
      const dx = (x - cx) / w;
      const val = Math.sqrt(dx * dx + dy * dy);
      d[y * w + x] = val;
      if (val > dMax) dMax = val;
    }
  }

  const rawField = new Float32Array(n);
  for (let i = 0; i < n; i++) rawField[i] = randn();
  const low = gaussianFilter(rawField, w, h, Math.min(w, h) / 10);
  let lowMax = 1e-6;
  for (let i = 0; i < n; i++) {
    const a = Math.abs(low[i]);
    if (a > lowMax) lowMax = a;
  }

  const rScale = 0.6 + 0.4 * rand();
  const outR = new Float32Array(n);
  const outG = new Float32Array(n);
  const outB = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    const dn = d[i] / dMax;
    let L = gain * (1 - radial * rScale * dn) * (0.75 + 0.25 * Math.pow(1 - dn, 1.2));
    L = Math.max(0.05, Math.min(1.0, L * (1 + 0.25 * (low[i] / lowMax))));

    const sigma = noise * (0.4 + 1.6 * (1 - L));
    const lr = Math.pow(clamp01(Math.pow(clamp01(img.r[i]), gammaDark) * cast[0] * L), 1 / gammaDark);
    const lg = Math.pow(clamp01(Math.pow(clamp01(img.g[i]), gammaDark) * cast[1] * L), 1 / gammaDark);
    const lb = Math.pow(clamp01(Math.pow(clamp01(img.b[i]), gammaDark) * cast[2] * L), 1 / gammaDark);

    outR[i] = clamp01(lr + randn() * sigma);
    outG[i] = clamp01(lg + randn() * sigma);
    outB[i] = clamp01(lb + randn() * sigma);
  }
  return { r: outR, g: outG, b: outB, w, h };
}

// ---------------------------------------------------------------- No-Reference Metrics

function computeMetrics(img) {
  const { w, h } = img;
  const n = w * h;
  const y = computeLuma(img);

  let sum = 0;
  for (let i = 0; i < n; i++) sum += y[i];
  const brightness = sum / n;

  const smooth = gaussianFilter(y, w, h, 1.0);
  const absHp = new Float32Array(n);
  for (let i = 0; i < n; i++) absHp[i] = Math.abs(y[i] - smooth[i]);

  const bins = 2048;
  const hist = new Uint32Array(bins);
  for (let i = 0; i < n; i++) {
    const idx = Math.min(bins - 1, Math.floor((absHp[i] / 0.5) * (bins - 1)));
    hist[idx]++;
  }
  let acc = 0;
  let med = 0;
  const half = n * 0.5;
  for (let i = 0; i < bins; i++) {
    acc += hist[i];
    if (acc >= half) {
      med = (i / (bins - 1)) * 0.5;
      break;
    }
  }
  const noise = (med / 0.6745) * 1.4826;

  let gradSum = 0;
  for (let py = 0; py < h; py++) {
    const y0 = Math.max(0, py - 1);
    const y1 = Math.min(h - 1, py + 1);
    const dyDiv = py === 0 || py === h - 1 ? 1 : 2;
    for (let px = 0; px < w; px++) {
      const x0 = Math.max(0, px - 1);
      const x1 = Math.min(w - 1, px + 1);
      const dxDiv = px === 0 || px === w - 1 ? 1 : 2;
      const gx = (y[py * w + x1] - y[py * w + x0]) / dxDiv;
      const gy = (y[y1 * w + px] - y[y0 * w + px]) / dyDiv;
      gradSum += Math.sqrt(gx * gx + gy * gy);
    }
  }
  const grad = gradSum / n;

  return { brightness, noise, grad };
}

// ---------------------------------------------------------------- Worker Message Loop

self.onmessage = function (e) {
  const msg = e.data;
  if (msg.type === "synthesize") {
    const img = rgbaToFloatRGB(msg.rgba, msg.w, msg.h);
    const dark = synthesizeLowLight(img, msg.seed || 42);
    const outRgba = floatRGBToRGBA(dark);
    self.postMessage(
      { type: "synthesized", id: msg.id, rgba: outRgba, w: msg.w, h: msg.h },
      [outRgba.buffer]
    );
    return;
  }

  if (msg.type === "process") {
    const { id, w, h, params } = msg;
    const img = rgbaToFloatRGB(msg.rgba, w, h);

    const inputMetrics = computeMetrics(img);
    self.postMessage({ type: "inputMetrics", id, metrics: inputMetrics });
    const adaptivePost = params.adaptivePost !== false;
    const noiseThreshold = params.noiseThreshold ?? 0.03;
    const postH = adaptivePost && inputMetrics.noise < noiseThreshold
      ? 0
      : (params.postH ?? 0.05);

    const pipeline = [
      {
        key: "gamma",
        fn: () => enhanceGamma(img, params.gammaBaseline ?? 0.45),
      },
      {
        key: "he",
        fn: () => enhanceHE(img),
      },
      {
        key: "clahe",
        fn: () => enhanceCLAHE(img, 0.01, 8, 8),
      },
      {
        key: "retinex_smooth",
        fn: () =>
          enhanceRetinex(img, {
            mode: "gaussian",
            denoise: false,
            gamma: 0.55,
            r: params.r ?? 15,
          }),
      },
      {
        key: "retinex_guided",
        fn: () =>
          enhanceRetinex(img, {
            mode: "guided",
            denoise: false,
            gamma: 0.55,
            r: params.r ?? 15,
            eps: 1e-3,
          }),
      },
      {
        key: "zerodcepp",
        fn: () => enhanceZeroDCE(img),
      },
      {
        key: "ours",
        fn: () =>
          enhanceRetinex(img, {
            mode: "guided",
            denoise: true,
            gamma: params.gamma ?? 0.5,
            r: params.r ?? 15,
            eps: 1e-3,
            denoiseH: params.denoiseH ?? 0.18,
            postH,
          }),
      },
    ];

    for (const step of pipeline) {
      const t0 = performance.now();
      const res = step.fn();
      const elapsedMs = Math.round(performance.now() - t0);
      const metrics = computeMetrics(res);
      const rgba = floatRGBToRGBA(res);
      self.postMessage(
        {
          type: "methodDone",
          id,
          key: step.key,
          rgba,
          w,
          h,
          metrics,
          elapsedMs,
        },
        [rgba.buffer]
      );
    }

    self.postMessage({ type: "allDone", id });
  }
};

}

// A Blob worker also works when index.html is opened directly via file://.
if (typeof window !== "undefined") {
  window.createEnhancementWorker = function () {
    const source =
      "var ZDPP_WEIGHTS_B64 = " + JSON.stringify(window.ZDPP_WEIGHTS_B64 || {}) + ";\n" +
      "(" + enhancementWorkerMain.toString() + ")();";
    const url = URL.createObjectURL(new Blob([source], { type: "text/javascript" }));
    try {
      return new Worker(url);
    } finally {
      URL.revokeObjectURL(url);
    }
  };
} else {
  enhancementWorkerMain();
}
