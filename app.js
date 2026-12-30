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

const RETINEXFORMER_CONFIGS = {
  official: {
    title: "官方预训练 Retinexformer",
    badge: "官方模型",
    url: "models/retinexformer.onnx",
    description: "仅使用官方 LOL_v1 权重，与主对比中的 Retinexformer 相同。",
  },
  ft_l1: {
    title: "500 对微调 · 普通 L1",
    badge: "L1 微调",
    url: "models/retinexformer_ft_l1.onnx",
    description: "使用 500 对合成数据微调的普通 L1 权重（20 epoch）。",
  },
  ft_dark_l1: {
    title: "500 对微调 · 暗部加权 L1",
    badge: "暗部加权 L1",
    url: "models/retinexformer_ft_dark_l1.onnx",
    description: "使用暗部加权 L1 权重，暗部权重为 1 + 2 × (1 − 参考亮度)。",
  },
};

const EXPLORE_MODES = [
  { key: "official", label: "官方", hint: "官方预训练权重" },
  { key: "ft_l1", label: "L1 微调", hint: "500 对合成微调" },
  { key: "ft_dark_l1", label: "暗部加权 L1", hint: "暗部加权损失" },
  { key: "gated", label: "噪声门控", hint: "输入噪声阈值 0.03" },
];

const EXPLORE_NOISE_THRESHOLD = 0.03;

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
  rfSessions: {},
  rfSessionPromises: {},
  ortConfigured: false,
  rfQueue: Promise.resolve(),
  inputMetricWaiters: [],
  explore: {
    open: false,
    mode: "official",
    requestId: 0,
    jobId: null,
    running: false,
    result: null,
    error: "",
    loadingText: "",
    dirty: true,
    cache: {},
  },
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
  exploreDetails: null,
  exploreModes: null,
  exploreRun: null,
  exploreDownload: null,
  exploreCanvas: null,
  exploreEmpty: null,
  exploreLoading: null,
  exploreModelTitle: null,
  exploreBadge: null,
  exploreDescription: null,
  exploreMetrics: null,
  exploreRuntime: null,
  exploreHint: null,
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

function createExplorePanel() {
  const panel = document.createElement("details");
  panel.id = "finetuneExplore";
  panel.className = "explore-panel";
  const modeButtons = EXPLORE_MODES.map((mode) => `
    <button
      type="button"
      class="explore-mode-btn${mode.key === state.explore.mode ? " active" : ""}"
      data-explore-mode="${mode.key}"
      aria-pressed="${mode.key === state.explore.mode ? "true" : "false"}"
      title="${mode.hint}"
    >${mode.label}</button>
  `).join("");

  panel.innerHTML = `
    <summary class="explore-summary">
      <span class="explore-summary-title">
        <span>微调探索</span>
        <span class="tag tag-explore">500 对合成数据</span>
      </span>
      <span class="muted explore-summary-hint">默认折叠 · 展开后按需加载两个微调模型</span>
    </summary>
    <div class="explore-body">
      <p class="explore-warning">
        <strong>范围提示：</strong>合成域探索；部分训练、验证图源与原基准重复，结果不代表真实夜景泛化。
      </p>
      <div class="explore-controls">
        <div class="explore-modes" id="exploreModes" role="group" aria-label="选择微调探索模型">
          ${modeButtons}
        </div>
        <div class="explore-actions">
          <button id="btnExploreRun" class="btn btn-primary" type="button">
            <i data-lucide="refresh-cw"></i>
            <span>运行探索</span>
          </button>
          <button id="btnExploreDownload" class="btn btn-secondary" type="button" disabled>
            <i data-lucide="download"></i>
            <span>下载结果</span>
          </button>
        </div>
      </div>
      <div class="explore-stage">
        <div class="explore-preview">
          <canvas id="exploreCanvas" aria-label="微调探索输出预览"></canvas>
          <div class="explore-empty" id="exploreEmpty">展开面板后按需运行当前模型</div>
          <div class="explore-loading" id="exploreLoading" hidden>加载模型中...</div>
        </div>
        <div class="explore-meta">
          <div class="explore-meta-head">
            <h3 id="exploreModelTitle">官方预训练 Retinexformer</h3>
            <span class="tag tag-explore" id="exploreBadge">官方模型</span>
          </div>
          <p class="explore-description" id="exploreDescription"></p>
          <div class="explore-metrics" id="exploreMetrics">
            <span>亮度 <b>-</b></span>
            <span>噪声 <b>-</b></span>
            <span>梯度 <b>-</b></span>
          </div>
          <p class="explore-runtime" id="exploreRuntime">尚未运行</p>
          <p class="explore-hint" id="exploreHint" role="status" aria-live="polite"></p>
        </div>
      </div>
    </div>
  `;
  return panel;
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
    if (group.key === "neural") {
      const explorePanel = createExplorePanel();
      section.appendChild(explorePanel);
      els.exploreDetails = explorePanel;
      els.exploreModes = explorePanel.querySelector("#exploreModes");
      els.exploreRun = explorePanel.querySelector("#btnExploreRun");
      els.exploreDownload = explorePanel.querySelector("#btnExploreDownload");
      els.exploreCanvas = explorePanel.querySelector("#exploreCanvas");
      els.exploreEmpty = explorePanel.querySelector("#exploreEmpty");
      els.exploreLoading = explorePanel.querySelector("#exploreLoading");
      els.exploreModelTitle = explorePanel.querySelector("#exploreModelTitle");
      els.exploreBadge = explorePanel.querySelector("#exploreBadge");
      els.exploreDescription = explorePanel.querySelector("#exploreDescription");
      els.exploreMetrics = explorePanel.querySelector("#exploreMetrics");
      els.exploreRuntime = explorePanel.querySelector("#exploreRuntime");
      els.exploreHint = explorePanel.querySelector("#exploreHint");
    }
    els.resultsRoot.appendChild(section);
  }
  renderExplore();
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

function configureOrtEnvironment() {
  if (state.ortConfigured) return;
  if (typeof ort === "undefined") {
    throw new Error("ONNX Runtime Web 未加载");
  }
  ort.env.logLevel = "error";
  ort.env.wasm.wasmPaths = new URL("vendor/onnxruntime/", document.baseURI).href;
  ort.env.wasm.numThreads = window.crossOriginIsolated
    ? Math.min(4, navigator.hardwareConcurrency || 1)
    : 1;
  ort.env.wasm.proxy = true;
  state.ortConfigured = true;
}

function retinexformerSession(modelKey = "official") {
  const config = RETINEXFORMER_CONFIGS[modelKey];
  if (!config) return Promise.reject(new Error(`未知模型：${modelKey}`));
  if (state.rfSessions[modelKey]) return Promise.resolve(state.rfSessions[modelKey]);
  if (state.rfSessionPromises[modelKey]) return state.rfSessionPromises[modelKey];

  const promise = (async () => {
    if (location.protocol === "file:") {
      throw new Error("浏览器不允许 file:// 加载模型，请通过 HTTP(S) 地址打开工作台");
    }
    configureOrtEnvironment();
    const response = await fetch(new URL(config.url, document.baseURI));
    if (!response.ok) {
      throw new Error(`${config.title} 模型文件加载失败（HTTP ${response.status}）`);
    }
    const model = await response.arrayBuffer();
    const session = await ort.InferenceSession.create(model, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    state.rfSessions[modelKey] = session;
    return session;
  })();
  state.rfSessionPromises[modelKey] = promise;
  promise.catch(() => {
    if (state.rfSessionPromises[modelKey] === promise) {
      state.rfSessionPromises[modelKey] = null;
    }
  });
  return promise;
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

function enqueueRetinexformer(task) {
  // ONNX Runtime runs one inference at a time across main cards and the
  // on-demand exploration panel. A rejected task must not poison the queue.
  const run = state.rfQueue.catch(() => {}).then(task);
  state.rfQueue = run.catch(() => {});
  return run;
}

function runRetinexformerJob(inputObj, jobId) {
  return enqueueRetinexformer(() => executeRetinexformerJob(inputObj, jobId));
}

async function executeRetinexformerJob(inputObj, jobId) {
  if (jobId !== state.jobId) return;
  const loading = document.getElementById("loading-retinexformer");
  if (loading) loading.textContent = state.rfSessions.official ? "推理中..." : "加载模型中...";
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

// ---------------------------------------------------------------- Fine-tune exploration (lazy, on demand)

function exploreSelection(modeKey) {
  if (modeKey === "gated") {
    return {
      title: "噪声门控（官方 + L1 微调）",
      badge: "阈值 0.03",
      description: "输入噪声低于 0.03 时使用官方模型；不低于 0.03 时使用普通 L1 微调模型。",
    };
  }
  const config = RETINEXFORMER_CONFIGS[modeKey] || RETINEXFORMER_CONFIGS.official;
  return {
    title: config.title,
    badge: config.badge,
    description: config.description,
  };
}

function clearCanvas(canvas) {
  if (canvas) canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
}

function renderExplore() {
  if (!els.exploreDetails) return;
  const ex = state.explore;
  const selection = exploreSelection(ex.mode);
  const rec = ex.result;

  els.exploreModes.querySelectorAll("[data-explore-mode]").forEach((button) => {
    const active = button.dataset.exploreMode === ex.mode;
    button.classList.toggle("active", active);
    button.setAttribute("aria-pressed", active ? "true" : "false");
    button.disabled = ex.running;
  });
  els.exploreRun.disabled = ex.running || !state.currentInput;
  els.exploreRun.querySelector("span").textContent = ex.running ? "运行中..." : "运行探索";
  els.exploreDownload.disabled = ex.running || !rec;

  els.exploreModelTitle.textContent = selection.title;
  els.exploreBadge.textContent = selection.badge;
  els.exploreDescription.textContent = selection.description;
  els.exploreHint.classList.remove("is-error");

  if (ex.running) {
    clearCanvas(els.exploreCanvas);
    els.exploreEmpty.hidden = true;
    els.exploreLoading.hidden = false;
    els.exploreLoading.textContent = ex.loadingText || "准备模型...";
    els.exploreMetrics.innerHTML = formatMetricsHTML(null);
    els.exploreRuntime.textContent = "正在运行探索模型...";
    els.exploreHint.textContent = ex.loadingText || "正在准备模型...";
    return;
  }

  if (ex.error) {
    clearCanvas(els.exploreCanvas);
    els.exploreEmpty.hidden = false;
    els.exploreEmpty.textContent = "本次探索未得到有效结果";
    els.exploreLoading.hidden = true;
    els.exploreMetrics.innerHTML = formatMetricsHTML(null);
    els.exploreRuntime.textContent = "不可用";
    els.exploreBadge.textContent = "运行失败";
    els.exploreHint.textContent = ex.error;
    els.exploreHint.classList.add("is-error");
    return;
  }

  if (!rec) {
    clearCanvas(els.exploreCanvas);
    els.exploreLoading.hidden = true;
    els.exploreEmpty.hidden = false;
    els.exploreEmpty.textContent = ex.dirty
      ? "图片或参数已更新，点击“运行探索”重新计算"
      : "展开面板后按需运行当前模型";
    els.exploreMetrics.innerHTML = formatMetricsHTML(null);
    els.exploreRuntime.textContent = "尚未运行";
    els.exploreHint.textContent = ex.dirty
      ? "输入已更新；点击“运行探索”加载当前选择。"
      : "模型按需加载；官方结果复用主对比，两个微调模型只在选中时下载。";
    return;
  }

  drawToCanvas(els.exploreCanvas, rec.rgba, rec.w, rec.h);
  els.exploreEmpty.hidden = true;
  els.exploreLoading.hidden = true;
  els.exploreMetrics.innerHTML = formatMetricsHTML(rec.metrics);
  els.exploreRuntime.textContent = `本次耗时 ${rec.elapsedMs} ms · 计算尺寸 ${rec.w}×${rec.h}`;

  if (rec.mode === "gated") {
    const useFineTuned = rec.targetModel === "ft_l1";
    const threshold = EXPLORE_NOISE_THRESHOLD.toFixed(3);
    els.exploreBadge.textContent = useFineTuned ? "使用 L1 微调" : "使用官方模型";
    els.exploreDescription.textContent =
      `输入噪声 ${rec.inputNoise.toFixed(4)} ${useFineTuned ? "≥" : "<"} ${threshold}，` +
      `本次使用${useFineTuned ? "普通 L1 微调模型" : "官方预训练模型"}。`;
    els.exploreHint.textContent = "门控只切换模型，不会改变输入或融合两个模型的输出。";
  } else {
    els.exploreHint.textContent = "结果仅保留在当前页面；切换图片或点击重新计算后需再次运行探索。";
  }
}

function setExploreLoading(text) {
  state.explore.loadingText = text;
  if (state.explore.running) renderExplore();
}

function invalidateExplore() {
  const ex = state.explore;
  ex.requestId += 1;
  ex.jobId = null;
  ex.running = false;
  ex.result = null;
  ex.error = "";
  ex.loadingText = "";
  ex.dirty = true;
  ex.cache = {};
  for (const waiter of state.inputMetricWaiters.splice(0)) waiter.resolve(null);
  renderExplore();
}

function waitForInputNoise(jobId) {
  const metrics = state.results.input?.metrics;
  if (metrics && Number.isFinite(metrics.noise)) return Promise.resolve(metrics.noise);
  return new Promise((resolve) => {
    state.inputMetricWaiters.push({ jobId, resolve });
  });
}

function downloadExploreResult() {
  const rec = state.explore.result;
  if (!rec) return;
  const canvas = document.createElement("canvas");
  drawToCanvas(canvas, rec.rgba, rec.w, rec.h);
  const link = document.createElement("a");
  const base = (state.sourceName || "image").replace(/\.[^.]+$/, "");
  link.download = `${base}_explore_${rec.targetModel}.png`;
  link.href = canvas.toDataURL("image/png");
  link.click();
}

async function runExplore(modeKey = state.explore.mode) {
  if (!state.currentInput) return;
  const ex = state.explore;
  const mode = EXPLORE_MODES.some((item) => item.key === modeKey) ? modeKey : "official";
  const inputObj = state.currentInput;
  const jobId = state.jobId;
  const requestId = ++ex.requestId;
  const isCurrent = () => requestId === ex.requestId && jobId === state.jobId;
  const started = performance.now();

  ex.mode = mode;
  ex.jobId = jobId;
  ex.running = true;
  ex.result = null;
  ex.error = "";
  ex.dirty = false;
  ex.loadingText = "正在确定模型...";
  renderExplore();

  try {
    let inputNoise = null;
    let targetModel = mode === "gated" ? null : mode;

    if (mode === "gated") {
      ex.loadingText = "正在读取输入噪声估计...";
      renderExplore();
      inputNoise = await waitForInputNoise(jobId);
      if (!isCurrent()) return;
      if (!Number.isFinite(inputNoise)) throw new Error("尚未得到有效的输入噪声估计");
      targetModel = inputNoise >= EXPLORE_NOISE_THRESHOLD ? "ft_l1" : "official";
    }

    let rec = null;
    if (targetModel === "official") {
      if (!state.results.retinexformer && !state.rfFinished) {
        setExploreLoading("等待官方模型的推理结果...");
        await state.rfQueue;
        if (!isCurrent()) return;
      }
      rec = state.results.retinexformer || null;
      if (!rec && state.errors.retinexformer) {
        throw new Error(state.errors.retinexformer);
      }
    } else {
      rec = ex.cache[targetModel] || null;
    }

    if (!rec) {
      const fineTuned = targetModel !== "official";
      if (!state.rfSessions[targetModel]) {
        setExploreLoading(fineTuned ? "正在加载微调模型..." : "正在加载官方模型...");
      } else {
        setExploreLoading("等待推理队列...");
      }
      const output = await enqueueRetinexformer(async () => {
        if (!isCurrent()) return null;
        const session = await retinexformerSession(targetModel);
        if (!isCurrent()) return null;
        setExploreLoading("正在推理...");
        return inferRetinexformer(session, inputObj);
      });
      if (!isCurrent() || !output) return;
      rec = {
        rgba: planarToRGBA(output),
        w: output.w,
        h: output.h,
        metrics: computeOutputMetrics(output),
        elapsedMs: Math.round(performance.now() - started),
      };
      ex.cache[targetModel] = rec;
    }

    if (!isCurrent()) return;
    ex.result = {
      ...rec,
      mode,
      targetModel,
      inputNoise,
    };
    ex.running = false;
    ex.loadingText = "";
    renderExplore();
  } catch (err) {
    if (!isCurrent()) return;
    ex.running = false;
    ex.loadingText = "";
    ex.error = err?.message || String(err);
    renderExplore();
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
  invalidateExplore();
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
    for (const waiter of state.inputMetricWaiters.splice(0)) {
      waiter.resolve(waiter.jobId === state.jobId ? msg.metrics.noise : null);
    }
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

  els.exploreDetails.addEventListener("toggle", () => {
    state.explore.open = els.exploreDetails.open;
    if (
      state.explore.open &&
      state.currentInput &&
      !state.explore.running &&
      !state.explore.result
    ) {
      runExplore(state.explore.mode);
    }
  });

  els.exploreModes.addEventListener("click", (e) => {
    const button = e.target.closest("[data-explore-mode]");
    if (!button || button.disabled) return;
    runExplore(button.dataset.exploreMode);
  });

  els.exploreRun.addEventListener("click", () => {
    if (state.currentInput) runExplore(state.explore.mode);
  });

  els.exploreDownload.addEventListener("click", downloadExploreResult);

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
