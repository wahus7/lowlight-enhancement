"use strict";

const METHODS = [
  { key: "input", title: "原始输入（暗光）", tag: "原图", isInput: true },
  { key: "ours", title: "本文方法（Ours）", tag: "引导+暗部NLM", isOurs: true },
  { key: "gamma", title: "直接 Gamma (0.45)", tag: "全局提亮" },
  { key: "he", title: "直方图均衡（HE）", tag: "全局均衡" },
  { key: "clahe", title: "CLAHE", tag: "局部自适应" },
  { key: "retinex_smooth", title: "Retinex（高斯光照）", tag: "无去噪" },
  { key: "retinex_guided", title: "Retinex（引导光照）", tag: "无去噪" },
];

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
  resultsGrid: document.getElementById("resultsGrid"),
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

function buildCards() {
  els.resultsGrid.innerHTML = "";
  for (const m of METHODS) {
    const card = document.createElement("article");
    card.className = "card" + (m.isOurs ? " is-ours" : "") + (m.isInput ? " is-input" : "");
    card.dataset.key = m.key;

    const tagClass = m.isOurs ? "tag tag-ours" : "tag tag-input";
    card.innerHTML = `
      <div class="card-head">
        <div class="card-title-wrap">
          <span class="card-title">${m.title}</span>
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

    els.resultsGrid.appendChild(card);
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

  els.metricsBody.innerHTML = METHODS.map((m) => {
    const rec = state.results[m.key];
    const met = rec?.metrics;
    const isBestNoise = !m.isInput && met && minNoise !== null && Math.abs(met.noise - minNoise) < 1e-6;
    return `
      <tr class="${m.isOurs ? "row-ours" : ""}">
        <td>${m.title}</td>
        <td>${met ? met.brightness.toFixed(3) : "-"}</td>
        <td class="${isBestNoise ? "best-val" : ""}">${met ? met.noise.toFixed(4) : "-"}</td>
        <td>${met ? met.grad.toFixed(4) : "-"}</td>
        <td>${m.isInput ? "-" : rec?.elapsedMs != null ? rec.elapsedMs + " ms" : "..."}</td>
      </tr>
    `;
  }).join("");
}

function getParams() {
  return {
    gamma: parseFloat(els.paramGamma.value),
    denoiseH: parseFloat(els.paramDenoise.value),
    postH: parseFloat(els.paramPost.value),
    r: 15,
    gammaBaseline: 0.45,
  };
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
    if (ld) ld.hidden = false;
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
  setStatus("正在计算 6 种增强方法...", true);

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
    state.results[msg.key] = {
      rgba: msg.rgba,
      w: msg.w,
      h: msg.h,
      metrics: msg.metrics,
      elapsedMs: msg.elapsedMs,
    };
    drawToCanvas(document.getElementById(`canvas-${msg.key}`), msg.rgba, msg.w, msg.h);
    const ld = document.getElementById(`loading-${msg.key}`);
    if (ld) ld.hidden = true;
    document.getElementById(`metrics-${msg.key}`).innerHTML = formatMetricsHTML(msg.metrics);
    document.getElementById(`time-${msg.key}`).textContent = `${msg.elapsedMs} ms`;
    if (msg.key === "ours") {
      els.btnDownloadOurs.disabled = false;
    }
    const doneCount = Object.keys(state.results).length - 1;
    setStatus(`已完成 ${doneCount} / 6 种方法...`, true);
    renderMetricsTable();
    return;
  }

  if (msg.type === "allDone") {
    setStatus("全部 6 种方法计算完成，点击任意结果可滑动对比", false);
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
