"use strict";

const GROUPS = [
  {
    key: "traditional",
    title: "传统图像处理",
    desc: "Gamma · HE · CLAHE · Retinex（高斯 / 引导）",
  },
  {
    key: "neural",
    title: "神经网络",
    desc: "官方预训练权重，仅推理",
  },
  {
    key: "ours",
    title: "我们的方法",
    desc: "引导滤波 + 暗部加权去噪 + 自适应后处理",
  },
];

const METHODS = [
  { key: "input", group: "input", title: "原始输入（暗光）", tag: "原图", isInput: true },
  { key: "gamma", group: "traditional", title: "直接 Gamma (0.45)", tag: "全局提亮" },
  { key: "he", group: "traditional", title: "直方图均衡（HE）", tag: "全局均衡" },
  { key: "clahe", group: "traditional", title: "CLAHE", tag: "局部自适应" },
  { key: "retinex_smooth", group: "traditional", title: "Retinex（高斯光照）", tag: "无去噪" },
  { key: "retinex_guided", group: "traditional", title: "Retinex（引导光照）", tag: "无去噪" },
  { key: "zerodcepp", group: "neural", title: "Zero-DCE++（预训练）", tag: "仅推理" },
  { key: "retinexformer", group: "neural", title: "Retinexformer（预训练）", tag: "仅推理" },
  { key: "ours", group: "ours", title: "本文方法（Ours）", tag: "引导+暗部NLM", isOurs: true },
];

const TOTAL_METHODS = METHODS.filter((method) => !method.isInput).length;

const state = {
  worker: null,
  jobId: 0,
  sourceImage: null,
  sourceName: "",
  maxSide: 480,
  currentInput: null,
  results: {},
  busy: false,
  modalKey: null,
  loadId: 0,
  inputLabel: "",
  errors: {},
  workerFinished: false,
  rfFinished: false,
  rfSession: null,
  rfSessionPromise: null,
  rfQueue: Promise.resolve(),
};

const els = {
  fileInput: document.getElementById("fileInput"),
  btnSynthesize: document.getElementById("btnSynthesize"),
  btnDownloadOurs: document.getElementById("btnDownloadOurs"),
  btnRerun: document.getElementById("btnRerun"),
  samplePills: document.getElementById("samplePills"),
  resControl: document.getElementById("resControl"),
  paramGamma: document.getElementById("paramGamma"),
  paramDenoise: document.getElementById("paramDenoise"),
  paramPost: document.getElementById("paramPost"),
  valGamma: document.getElementById("valGamma"),
  valDenoise: document.getElementById("valDenoise"),
  valPost: document.getElementById("valPost"),
  statusDot: document.getElementById("statusDot"),
  statusText: document.getElementById("statusText"),
  imageMeta: document.getElementById("imageMeta"),
  resultsRoot: document.getElementById("resultsRoot"),
  metricsBody: document.getElementById("metricsBody"),
  dropZone: document.getElementById("dropZone"),
  compareModal: document.getElementById("compareModal"),
  modalBackdrop: document.getElementById("modalBackdrop"),
  modalClose: document.getElementById("modalClose"),
  modalTitle: document.getElementById("modalTitle"),
  modalSub: document.getElementById("modalSub"),
  modalDownload: document.getElementById("modalDownload"),
  splitStage: document.getElementById("splitStage"),
  splitBefore: document.getElementById("splitBefore"),
  splitAfter: document.getElementById("splitAfter"),
  splitBeforeWrap: document.getElementById("splitBeforeWrap"),
  splitDivider: document.getElementById("splitDivider"),
  splitTagRight: document.getElementById("splitTagRight"),
  splitRange: document.getElementById("splitRange"),
};

function initIcons() {
  if (window.lucide && typeof window.lucide.createIcons === "function") {
    window.lucide.createIcons();
  }
}

function createWorker() {
  if (state.worker) {
    state.worker.terminate();
  }
  const w = window.createEnhancementWorker();
  w.onmessage = handleWorkerMessage;
  w.onerror = (err) => {
    if (state.worker !== w) return;
    failJob("计算出错：" + err.message + "，可点击重新计算重试");
  };
  state.worker = w;
}

function failJob(message) {
  if (state.worker) state.worker.terminate();
  state.worker = null;
  document.querySelectorAll(".card-loading").forEach((el) => { el.hidden = true; });
  setStatus(message, false);
}

function postJob(message, transfer) {
  try {
    if (!state.worker) createWorker();
    state.worker.postMessage(message, transfer);
  } catch (err) {
    failJob("无法启动计算：" + err.message + "，请点击重新计算重试");
  }
}

function setStatus(text, busy) {
  state.busy = busy;
  els.statusText.textContent = text;
  els.statusDot.classList.toggle("busy", busy);
  els.btnRerun.disabled = busy || !state.currentInput;
  els.btnSynthesize.disabled = busy || !state.currentInput;
}

function createMethodCard(m) {
  const card = document.createElement("article");
  card.className = "card" + (m.isOurs ? " is-ours" : "") + (m.isInput ? " is-input" : "");
  card.dataset.key = m.key;

  const tagClass = m.isOurs ? "tag tag-ours" : "tag tag-input";
  card.innerHTML = `
    <div class="card-head">
      <div class="card-title-wrap">
        <span class="card-title" title="${m.title}">${m.title}</span>
        <span class="${tagClass}">${m.tag}</span>
      </div>
      <div class="card-tools">
        ${m.isInput ? "" : `
          <button class="mini-btn" data-action="compare" title="滑动对比原图">
            <i data-lucide="columns-2"></i>
          </button>
          <button class="mini-btn" data-action="download" title="下载结果 PNG">
            <i data-lucide="download"></i>
          </button>
        `}
      </div>
    </div>
    <div class="canvas-box" data-action="${m.isInput ? "" : "compare"}">
      <canvas id="canvas-${m.key}"></canvas>
      <div class="card-loading" id="loading-${m.key}" hidden>计算中...</div>
    </div>
    <div class="card-foot">
      <div class="card-metrics" id="metrics-${m.key}">
        <span>亮度 <b>-</b></span>
        <span>噪声 <b>-</b></span>
        <span>梯度 <b>-</b></span>
      </div>
      <span id="time-${m.key}">-</span>
    </div>
  `;

  card.addEventListener("click", (e) => {
    const target = e.target.closest("[data-action]");
    if (!target) return;
    const action = target.dataset.action;
    if (action === "compare" && state.results[m.key]) {
      openCompareModal(m.key);
    } else if (action === "download" && state.results[m.key]) {
      downloadResult(m.key);
    }
  });
  return card;
}

function buildCards() {
  els.resultsRoot.innerHTML = "";

  const inputGrid = document.createElement("div");
  inputGrid.className = "grid input-grid";
  inputGrid.appendChild(createMethodCard(METHODS.find((method) => method.isInput)));
  els.resultsRoot.appendChild(inputGrid);

  for (const group of GROUPS) {
    const items = METHODS.filter((method) => method.group === group.key);
    const section = document.createElement("section");
    section.className = "method-section";
    section.dataset.group = group.key;

    const head = document.createElement("div");
    head.className = "section-head group-head";
    head.innerHTML = `
      <div class="group-title-wrap">
        <h2>${group.title}</h2>
        <span class="muted">${group.desc}</span>
      </div>
      <span class="group-count">${items.length} 种</span>
    `;
    const grid = document.createElement("div");
    grid.className = "grid";
    for (const method of items) grid.appendChild(createMethodCard(method));
    section.append(head, grid);
    els.resultsRoot.appendChild(section);
  }
  initIcons();
}

function drawToCanvas(canvas, rgba, w, h) {
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  const imgData = new ImageData(new Uint8ClampedArray(rgba), w, h);
  ctx.putImageData(imgData, 0, 0);
}

function formatMetricsHTML(m) {
  if (!m) {
    return `<span>亮度 <b>-</b></span><span>噪声 <b>-</b></span><span>梯度 <b>-</b></span>`;
  }
  return `
    <span>亮度 <b>${m.brightness.toFixed(3)}</b></span>
    <span>噪声 <b>${m.noise.toFixed(3)}</b></span>
    <span>梯度 <b>${m.grad.toFixed(3)}</b></span>
  `;
}

function renderMetricsTable() {
  const doneNoise = METHODS.filter((m) => !m.isInput && state.results[m.key]?.metrics)
    .map((m) => state.results[m.key].metrics.noise);
  const minNoise = doneNoise.length ? Math.min(...doneNoise) : null;

  const rowFor = (m) => {
    const rec = state.results[m.key];
    const met = rec?.metrics;
    const isBestNoise = !m.isInput && met && minNoise !== null && Math.abs(met.noise - minNoise) < 1e-6;
    const errored = Boolean(state.errors[m.key]);
    const elapsed = m.isInput ? "-" : rec?.elapsedMs != null ? rec.elapsedMs + " ms" : errored ? "不可用" : "...";
    return `
      <tr class="${m.isOurs ? "row-ours" : ""}">
        <td>${m.title}</td>
        <td>${met ? met.brightness.toFixed(3) : "-"}</td>
        <td class="${isBestNoise ? "best-val" : ""}">${met ? met.noise.toFixed(4) : "-"}</td>
        <td>${met ? met.grad.toFixed(4) : "-"}</td>
        <td>${elapsed}</td>
      </tr>
    `;
  };

  let html = rowFor(METHODS.find((method) => method.isInput));
  for (const group of GROUPS) {
    html += `<tr class="metrics-group-row"><td colspan="5">${group.title}</td></tr>`;
    html += METHODS.filter((method) => method.group === group.key).map(rowFor).join("");
  }
  els.metricsBody.innerHTML = html;
}

function getParams() {
  return {
    gamma: parseFloat(els.paramGamma.value),
    denoiseH: parseFloat(els.paramDenoise.value),
    postH: parseFloat(els.paramPost.value),
    adaptivePost: true,
    noiseThreshold: 0.03,
    r: 15,
    gammaBaseline: 0.45,
  };
}

// ---------------------------------------------------------------- Retinexformer (ONNX Runtime Web)

function metricReflectIndex(i, len) {
  if (len <= 1) return 0;
  while (i < 0 || i >= len) {
    if (i < 0) i = -i - 1;
    if (i >= len) i = 2 * len - i - 1;
  }
  return i;
}

function metricsGaussianFilter(src, w, h, sigma) {
  if (sigma <= 0.05) return new Float32Array(src);
  const radius = Math.max(1, Math.ceil(sigma * 3));
  const size = 2 * radius + 1;
  const kernel = new Float32Array(size);
  const s2 = 2 * sigma * sigma;
  let ksum = 0;
  for (let i = -radius; i <= radius; i++) {
    const value = Math.exp(-(i * i) / s2);
    kernel[i + radius] = value;
    ksum += value;
  }
  for (let i = 0; i < size; i++) kernel[i] /= ksum;

  const tmp = new Float32Array(w * h);
  const dst = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        acc += src[row + metricReflectIndex(x + k, w)] * kernel[k + radius];
      }
      tmp[row + x] = acc;
    }
  }
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        acc += tmp[metricReflectIndex(y + k, h) * w + x] * kernel[k + radius];
      }
      dst[row + x] = acc;
    }
  }
  return dst;
}

function computeOutputMetrics(img) {
  const { w, h, r, g, b } = img;
  const n = w * h;
  const y = new Float32Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    y[i] = r[i] * 0.299 + g[i] * 0.587 + b[i] * 0.114;
    sum += y[i];
  }
  const brightness = sum / n;

  const smooth = metricsGaussianFilter(y, w, h, 1.0);
  const bins = 2048;
  const hist = new Uint32Array(bins);
  for (let i = 0; i < n; i++) {
    const hp = Math.abs(y[i] - smooth[i]);
    const idx = Math.min(bins - 1, Math.floor((hp / 0.5) * (bins - 1)));
    hist[idx]++;
  }
  let acc = 0;
  let median = 0;
  for (let i = 0; i < bins; i++) {
    acc += hist[i];
    if (acc >= n * 0.5) {
      median = (i / (bins - 1)) * 0.5;
      break;
    }
  }
  const noise = (median / 0.6745) * 1.4826;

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
  return { brightness, noise, grad: gradSum / n };
}

function planarToRGBA(img) {
  const { w, h, r, g, b } = img;
  const n = w * h;
  const rgba = new Uint8ClampedArray(n * 4);
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    rgba[j] = Math.round(Math.max(0, Math.min(1, r[i])) * 255);
    rgba[j + 1] = Math.round(Math.max(0, Math.min(1, g[i])) * 255);
    rgba[j + 2] = Math.round(Math.max(0, Math.min(1, b[i])) * 255);
    rgba[j + 3] = 255;
  }
  return rgba;
}

function retinexformerSession() {
  if (state.rfSession) return Promise.resolve(state.rfSession);
  if (state.rfSessionPromise) return state.rfSessionPromise;

  state.rfSessionPromise = (async () => {
    if (location.protocol === "file:") {
      throw new Error("浏览器不允许 file:// 加载模型，请通过 HTTP(S) 地址打开工作台");
    }
    if (typeof ort === "undefined") {
      throw new Error("ONNX Runtime Web 未加载");
    }
    ort.env.logLevel = "error";
    ort.env.wasm.wasmPaths = new URL("vendor/onnxruntime/", document.baseURI).href;
    ort.env.wasm.numThreads = window.crossOriginIsolated
      ? Math.min(4, navigator.hardwareConcurrency || 1)
      : 1;
    ort.env.wasm.proxy = true;

    const response = await fetch(new URL("models/retinexformer.onnx", document.baseURI));
    if (!response.ok) {
      throw new Error(`模型文件加载失败（HTTP ${response.status}）`);
    }
    const model = await response.arrayBuffer();
    state.rfSession = await ort.InferenceSession.create(model, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    return state.rfSession;
  })();

  state.rfSessionPromise.catch(() => {
    state.rfSessionPromise = null;
  });
  return state.rfSessionPromise;
}

async function inferRetinexformer(session, inputObj) {
  const { rgba, w, h } = inputObj;
  // Python's (-h) % 4 is always non-negative; JavaScript's remainder keeps
  // the negative sign, so compute the right/bottom padding explicitly.
  const padH = (4 - (h % 4)) % 4;
  const padW = (4 - (w % 4)) % 4;
  const H = h + padH;
  const W = w + padW;
  const plane = H * W;
  const input = new Float32Array(3 * plane);

  // Reflect-pad bottom/right to a multiple of 4, matching retinexformer_torch.py.
  for (let c = 0; c < 3; c++) {
    const base = c * plane;
    for (let y = 0; y < H; y++) {
      const sy = y < h ? y : h - 1 - Math.abs((h - 1) - y);
      for (let x = 0; x < W; x++) {
        const sx = x < w ? x : w - 1 - Math.abs((w - 1) - x);
        input[base + y * W + x] = rgba[(sy * w + sx) * 4 + c] / 255;
      }
    }
  }

  const tensor = new ort.Tensor("float32", input, [1, 3, H, W]);
  const outputs = await session.run({ input: tensor });
  const outputTensor = outputs.output || Object.values(outputs)[0];
  const data = outputTensor.data;
  const expectedDims = [1, 3, H, W].join("x");
  const actualDims = Array.isArray(outputTensor.dims) ? outputTensor.dims.join("x") : "unknown";
  if (actualDims !== expectedDims || data.length !== 3 * plane) {
    throw new Error(`模型输出尺寸异常（期望 ${expectedDims}，实际 ${actualDims}）`);
  }
  for (let i = 0; i < data.length; i++) {
    if (!Number.isFinite(data[i])) {
      throw new Error("模型输出包含 NaN 或 Inf 等无效数值，未纳入结果");
    }
  }
  const n = w * h;
  const r = new Float32Array(n);
  const g = new Float32Array(n);
  const b = new Float32Array(n);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const di = y * w + x;
      const si = y * W + x;
      r[di] = Math.max(0, Math.min(1, data[si]));
      g[di] = Math.max(0, Math.min(1, data[plane + si]));
      b[di] = Math.max(0, Math.min(1, data[2 * plane + si]));
    }
  }
  return { r, g, b, w, h };
}

function runRetinexformerJob(inputObj, jobId) {
  // ONNX Runtime runs one inference at a time. A newer request waits for the
  // in-flight run; stale queued requests return before touching the canvases.
  state.rfQueue = state.rfQueue.catch(() => {}).then(() =>
    executeRetinexformerJob(inputObj, jobId)
  );
  return state.rfQueue;
}

async function executeRetinexformerJob(inputObj, jobId) {
  if (jobId !== state.jobId) return;
  const loading = document.getElementById("loading-retinexformer");
  if (loading) loading.textContent = state.rfSession ? "推理中..." : "加载模型中...";
  try {
    const started = performance.now();
    const session = await retinexformerSession();
    if (jobId !== state.jobId) return;
    if (loading) loading.textContent = "推理中...";
    const output = await inferRetinexformer(session, inputObj);
    if (jobId !== state.jobId) return;
    state.rfFinished = true;
    recordMethodResult("retinexformer", {
      rgba: planarToRGBA(output),
      w: output.w,
      h: output.h,
      metrics: computeOutputMetrics(output),
      elapsedMs: Math.round(performance.now() - started),
    });
    maybeFinish();
  } catch (err) {
    if (jobId !== state.jobId) return;
    state.rfFinished = true;
    markMethodError("retinexformer", err?.message || String(err));
    maybeFinish();
  }
}

function resizeSourceToRGBA(source, maxSide) {
  const sw = source.naturalWidth || source.width;
  const sh = source.naturalHeight || source.height;
  const scale = Math.min(1, maxSide / Math.max(sw, sh));
  const w = Math.max(16, Math.round(sw * scale));
  const h = Math.max(16, Math.round(sh * scale));

  const off = document.createElement("canvas");
  off.width = w;
  off.height = h;
  const ctx = off.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(source, 0, 0, w, h);
  const data = ctx.getImageData(0, 0, w, h).data;
  return { rgba: new Uint8ClampedArray(data), w, h, origW: sw, origH: sh };
}

function runPipelineOnInput(inputObj, label) {
  closeCompareModal();
  state.inputLabel = label;
  state.currentInput = inputObj;
  state.errors = {};
  state.workerFinished = false;
  state.rfFinished = false;
  state.results = {
    input: { rgba: inputObj.rgba, w: inputObj.w, h: inputObj.h, metrics: null, elapsedMs: 0 },
  };
  els.btnDownloadOurs.disabled = true;

  drawToCanvas(document.getElementById("canvas-input"), inputObj.rgba, inputObj.w, inputObj.h);
  document.getElementById("metrics-input").innerHTML = formatMetricsHTML(null);
  document.getElementById("time-input").textContent = `${inputObj.w}×${inputObj.h}`;

  for (const m of METHODS) {
    if (m.isInput) continue;
    const ld = document.getElementById(`loading-${m.key}`);
    if (ld) {
      ld.hidden = false;
      ld.textContent = "计算中...";
      ld.title = "";
    }
    const canvas = document.getElementById(`canvas-${m.key}`);
    canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
    document.getElementById(`metrics-${m.key}`).innerHTML = formatMetricsHTML(null);
    document.getElementById(`time-${m.key}`).textContent = "...";
  }

  renderMetricsTable();
  els.imageMeta.textContent = `${label} · 计算尺寸 ${inputObj.w}×${inputObj.h}`;

  if (state.busy && state.worker) {
    state.worker.terminate();
    state.worker = null;
  }

  state.jobId += 1;
  const jobId = state.jobId;
  setStatus(`正在计算 ${TOTAL_METHODS} 种增强方法...`, true);

  const bufCopy = new Uint8ClampedArray(inputObj.rgba);
  postJob(
    {
      type: "process",
      id: jobId,
      rgba: bufCopy,
      w: inputObj.w,
      h: inputObj.h,
      params: getParams(),
    },
    [bufCopy.buffer]
  );
  runRetinexformerJob(inputObj, jobId);
}

function finishedMethodCount() {
  return Object.keys(state.results).filter((key) => key !== "input").length +
    Object.keys(state.errors).length;
}

function recordMethodResult(key, rec) {
  const metricsValid = rec.metrics && ["brightness", "noise", "grad"]
    .every((name) => Number.isFinite(rec.metrics[name]));
  if (!metricsValid) {
    markMethodError(key, "输出包含 NaN 或 Inf 等无效数值，未纳入结果");
    return;
  }
  state.results[key] = rec;
  delete state.errors[key];
  drawToCanvas(document.getElementById(`canvas-${key}`), rec.rgba, rec.w, rec.h);
  const loading = document.getElementById(`loading-${key}`);
  if (loading) {
    loading.hidden = true;
    loading.textContent = "计算中...";
    loading.title = "";
  }
  document.getElementById(`metrics-${key}`).innerHTML = formatMetricsHTML(rec.metrics);
  document.getElementById(`time-${key}`).textContent = `${rec.elapsedMs} ms`;
  if (key === "ours") {
    els.btnDownloadOurs.disabled = false;
  }
  const done = finishedMethodCount();
  if (done < TOTAL_METHODS) {
    setStatus(`已完成 ${done} / ${TOTAL_METHODS} 种方法...`, true);
  }
  renderMetricsTable();
}

function markMethodError(key, message) {
  state.errors[key] = message;
  delete state.results[key];
  const loading = document.getElementById(`loading-${key}`);
  if (loading) {
    loading.hidden = false;
    loading.textContent = "模型不可用";
    loading.title = message;
  }
  document.getElementById(`time-${key}`).textContent = "不可用";
  document.getElementById(`metrics-${key}`).innerHTML = formatMetricsHTML(null);
  renderMetricsTable();
}

function maybeFinish() {
  if (!state.workerFinished || !state.rfFinished) return;
  const failures = Object.entries(state.errors);
  if (failures.length) {
    const detail = failures.map(([key, message]) => {
      const method = METHODS.find((item) => item.key === key);
      return `${method ? method.title : key}：${message}`;
    }).join("；");
    setStatus(`已完成 ${TOTAL_METHODS - failures.length} / ${TOTAL_METHODS} 种方法；${detail}`, false);
  } else {
    setStatus(`全部 ${TOTAL_METHODS} 种方法计算完成，点击任意结果可滑动对比`, false);
  }
}

function handleWorkerMessage(e) {
  const msg = e.data;
  if (msg.id !== state.jobId) return;

  if (msg.type === "synthesized") {
    const darkInput = { rgba: msg.rgba, w: msg.w, h: msg.h };
    runPipelineOnInput(darkInput, `${state.sourceName} (合成暗光)`);
    return;
  }

  if (msg.type === "inputMetrics") {
    state.results.input.metrics = msg.metrics;
    document.getElementById("metrics-input").innerHTML = formatMetricsHTML(msg.metrics);
    renderMetricsTable();
    return;
  }

  if (msg.type === "methodDone") {
    recordMethodResult(msg.key, {
      rgba: msg.rgba,
      w: msg.w,
      h: msg.h,
      metrics: msg.metrics,
      elapsedMs: msg.elapsedMs,
    });
    return;
  }

  if (msg.type === "allDone") {
    state.workerFinished = true;
    maybeFinish();
  }
}

function loadImageElement(src, name, autoSynthesize = false) {
  const loadId = ++state.loadId;
  setStatus("正在加载图片...", state.busy);
  const img = new Image();
  img.onload = () => {
    if (src.startsWith("blob:")) URL.revokeObjectURL(src);
    if (loadId !== state.loadId) return;
    try {
      state.sourceImage = img;
      state.sourceName = name;
      const resized = resizeSourceToRGBA(img, state.maxSide);
      if (autoSynthesize) {
        triggerSynthesize(resized);
      } else {
        runPipelineOnInput(resized, name);
      }
    } catch (err) {
      failJob("图片处理失败：" + err.message);
    }
  };
  img.onerror = () => {
    if (src.startsWith("blob:")) URL.revokeObjectURL(src);
    if (loadId === state.loadId) setStatus("图片加载失败，请选择有效的 JPG、PNG 或 WebP 图片", state.busy);
  };
  img.src = location.protocol === "file:" && window.LOCAL_SAMPLES?.[src]
    ? window.LOCAL_SAMPLES[src] : src;
}

function triggerSynthesize(baseInput) {
  const target = baseInput || state.currentInput;
  if (!target) return;
  if (state.busy && state.worker) {
    state.worker.terminate();
    state.worker = null;
  }
  state.jobId += 1;
  const jobId = state.jobId;
  setStatus("正在按 I = R⊙L + 噪声 合成暗光输入...", true);
  const copy = new Uint8ClampedArray(target.rgba);
  postJob(
    {
      type: "synthesize",
      id: jobId,
      rgba: copy,
      w: target.w,
      h: target.h,
      seed: Math.floor(Math.random() * 10000),
    },
    [copy.buffer]
  );
}

function handleFile(file) {
  if (!file) return;
  if (!file.type.startsWith("image/") && !/\.(png|jpe?g|webp|gif|bmp|avif)$/i.test(file.name)) {
    setStatus("请选择图片文件（JPG、PNG、WebP 等）", state.busy);
    return;
  }
  clearActiveSample();
  const url = URL.createObjectURL(file);
  loadImageElement(url, file.name);
}

function clearActiveSample() {
  els.samplePills.querySelectorAll(".pill").forEach((b) => b.classList.remove("active"));
}

function downloadResult(key) {
  const rec = state.results[key];
  if (!rec) return;
  const c = document.createElement("canvas");
  drawToCanvas(c, rec.rgba, rec.w, rec.h);
  const a = document.createElement("a");
  const base = (state.sourceName || "image").replace(/\.[^.]+$/, "");
  a.download = `${base}_${key}.png`;
  a.href = c.toDataURL("image/png");
  a.click();
}

// ---------------------------------------------------------------- Split Compare Modal

function setSplitPercent(pct) {
  const clamped = Math.max(0, Math.min(100, pct));
  els.splitBeforeWrap.style.clipPath = `inset(0 ${100 - clamped}% 0 0)`;
  els.splitDivider.style.left = `${clamped}%`;
  els.splitRange.value = String(Math.round(clamped));
}

function openCompareModal(key) {
  const meta = METHODS.find((m) => m.key === key);
  const rec = state.results[key];
  const inp = state.results.input;
  if (!meta || !rec || !inp) return;

  state.modalKey = key;
  els.modalTitle.textContent = `原图 vs ${meta.title}`;
  els.modalSub.textContent = `亮度 ${rec.metrics.brightness.toFixed(3)} · 噪声 ${rec.metrics.noise.toFixed(4)} · 梯度 ${rec.metrics.grad.toFixed(4)}`;
  els.splitTagRight.textContent = meta.title;

  drawToCanvas(els.splitBefore, inp.rgba, inp.w, inp.h);
  drawToCanvas(els.splitAfter, rec.rgba, rec.w, rec.h);
  setSplitPercent(50);

  els.compareModal.hidden = false;
  initIcons();
}

function closeCompareModal() {
  els.compareModal.hidden = true;
  state.modalKey = null;
}

// ---------------------------------------------------------------- Events

function bindEvents() {
  els.fileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) handleFile(file);
    e.target.value = "";
  });

  els.samplePills.addEventListener("click", (e) => {
    const btn = e.target.closest(".pill");
    if (!btn) return;
    clearActiveSample();
    btn.classList.add("active");
    loadImageElement(btn.dataset.src, btn.dataset.name, btn.dataset.synth === "1");
  });

  els.resControl.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    els.resControl.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.maxSide = parseInt(btn.dataset.max, 10);
    if (state.sourceImage) {
      const resized = resizeSourceToRGBA(state.sourceImage, state.maxSide);
      runPipelineOnInput(resized, state.sourceName);
    }
  });

  const syncSlider = (input, label) => {
    input.addEventListener("input", () => {
      label.textContent = parseFloat(input.value).toFixed(2);
    });
  };
  syncSlider(els.paramGamma, els.valGamma);
  syncSlider(els.paramDenoise, els.valDenoise);
  syncSlider(els.paramPost, els.valPost);

  els.btnRerun.addEventListener("click", () => {
    if (state.currentInput) {
      runPipelineOnInput(state.currentInput, state.inputLabel);
    }
  });

  els.btnSynthesize.addEventListener("click", () => {
    triggerSynthesize(state.currentInput);
  });

  els.btnDownloadOurs.addEventListener("click", () => downloadResult("ours"));

  let dragDepth = 0;
  window.addEventListener("dragenter", (e) => {
    e.preventDefault();
    dragDepth++;
    els.dropZone.classList.add("visible");
  });
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) els.dropZone.classList.remove("visible");
  });
  window.addEventListener("drop", (e) => {
    e.preventDefault();
    dragDepth = 0;
    els.dropZone.classList.remove("visible");
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFile(file);
  });

  els.modalClose.addEventListener("click", closeCompareModal);
  els.modalBackdrop.addEventListener("click", closeCompareModal);
  els.modalDownload.addEventListener("click", () => {
    if (state.modalKey) downloadResult(state.modalKey);
  });
  els.splitRange.addEventListener("input", (e) => {
    setSplitPercent(parseFloat(e.target.value));
  });

  let draggingSplit = false;
  const updateSplitFromPointer = (clientX) => {
    const rect = els.splitStage.getBoundingClientRect();
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplitPercent(pct);
  };
  els.splitStage.addEventListener("pointerdown", (e) => {
    draggingSplit = true;
    els.splitStage.setPointerCapture(e.pointerId);
    updateSplitFromPointer(e.clientX);
  });
  els.splitStage.addEventListener("pointermove", (e) => {
    if (draggingSplit) updateSplitFromPointer(e.clientX);
  });
  els.splitStage.addEventListener("pointerup", () => {
    draggingSplit = false;
  });

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !els.compareModal.hidden) {
      closeCompareModal();
    }
  });
}

// ---------------------------------------------------------------- Boot

buildCards();
bindEvents();
initIcons();

const firstSample = els.samplePills.querySelector(".pill.active");
if (firstSample) {
  loadImageElement(firstSample.dataset.src, firstSample.dataset.name, firstSample.dataset.synth === "1");
}
