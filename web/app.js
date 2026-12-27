(() => {
  "use strict";

  const state = {
    mode: "replay",
    traces: [],
    selectedTraceId: "",
    uploadedFileId: null,
    image: null,
    imageWidth: 0,
    imageHeight: 0,
    steps: [],
    activeStepIndex: null,
    hitTargets: [],
    layers: {
      box: true,
      mask: true,
      zoom: true,
      som: true,
    },
    view: {
      scale: 1,
      offsetX: 0,
      offsetY: 0,
    },
    isPanning: false,
    panStartX: 0,
    panStartY: 0,
    panMoved: false,
    streaming: false,
    abortController: null,
  };

  const els = {
    modeSwitcher: document.getElementById("modeSwitcher"),
    tracePicker: document.getElementById("tracePicker"),
    imageUpload: document.getElementById("imageUpload"),
    runBtn: document.getElementById("runBtn"),
    stepCounter: document.getElementById("stepCounter"),
    tokenCounter: document.getElementById("tokenCounter"),
    usdCounter: document.getElementById("usdCounter"),
    vramLabel: document.getElementById("vramLabel"),
    vramValue: document.getElementById("vramValue"),
    vramFill: document.getElementById("vramFill"),
    layerToggles: document.getElementById("layerToggles"),
    zoomOutBtn: document.getElementById("zoomOutBtn"),
    zoomInBtn: document.getElementById("zoomInBtn"),
    fitViewBtn: document.getElementById("fitViewBtn"),
    zoomReadout: document.getElementById("zoomReadout"),
    canvasStage: document.getElementById("canvasStage"),
    canvas: document.getElementById("evidenceCanvas"),
    canvasEmpty: document.getElementById("canvasEmpty"),
    queryInput: document.getElementById("queryInput"),
    statusDot: document.getElementById("statusDot"),
    statusText: document.getElementById("statusText"),
    answerBanner: document.getElementById("answerBanner"),
    answerText: document.getElementById("answerText"),
    timelineList: document.getElementById("timelineList"),
    timelineEmpty: document.getElementById("timelineEmpty"),
  };

  const ctx = els.canvas.getContext("2d");

  const LAYER_COLORS = {
    box: { stroke: "#22c55e", fill: "rgba(34, 197, 94, 0.14)", badge: "#16a34a" },
    mask: { stroke: "#38bdf8", fill: "rgba(56, 189, 248, 0.24)", badge: "#0284c7" },
    zoom: { stroke: "#f59e0b", fill: "rgba(245, 158, 11, 0.08)", badge: "#d97706" },
    som: { stroke: "#c084fc", fill: "rgba(192, 132, 252, 0.18)", badge: "#9333ea" },
  };

  function setStatus(kind, message) {
    els.statusDot.className = "status-dot" + (kind ? ` ${kind}` : "");
    els.statusText.textContent = message;
  }

  function formatUsd(val) {
    const num = Number(val) || 0;
    return `$${num.toFixed(4)}`;
  }

  function updateTelemetry(currentSteps, totalSteps, tokens, usd) {
    els.stepCounter.textContent = `${currentSteps} / ${totalSteps}`;
    els.tokenCounter.textContent = (Number(tokens) || 0).toLocaleString();
    els.usdCounter.textContent = formatUsd(usd);
  }

  function updateRunButtonLabel() {
    if (state.streaming) {
      els.runBtn.textContent = "Stop";
      return;
    }
    els.runBtn.textContent = state.mode === "replay" ? "Replay Trace" : "Investigate";
  }

  /* ─── Health / VRAM Polling ────────────────────────────────────────────── */
  async function pollHealth() {
    try {
      const res = await fetch("/api/health", { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      if (data.vram && data.vram.available && data.vram.total_gb > 0) {
        const used = Number(data.vram.allocated_gb || 0);
        const total = Number(data.vram.total_gb);
        const pct = Math.min(100, Math.max(0, (used / total) * 100));
        els.vramLabel.textContent = data.vram.device_name ? data.vram.device_name.replace("NVIDIA GeForce ", "") : "CUDA VRAM";
        els.vramValue.textContent = `${used.toFixed(2)} / ${total.toFixed(1)} GB`;
        els.vramFill.style.width = `${pct.toFixed(1)}%`;
      } else {
        els.vramLabel.textContent = "VRAM";
        els.vramValue.textContent = "CPU Fallback";
        els.vramFill.style.width = "0%";
      }
    } catch {
      els.vramValue.textContent = "Offline";
    }
  }

  /* ─── Trace Loading ────────────────────────────────────────────────────── */
  async function loadTraceList(preferredTrace = "") {
    try {
      const res = await fetch("/api/traces", { cache: "no-store" });
      if (!res.ok) return;
      const traces = await res.json();
      state.traces = Array.isArray(traces) ? traces : [];
      els.tracePicker.innerHTML = "";
      if (state.traces.length === 0) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "No traces loaded";
        els.tracePicker.appendChild(opt);
        state.selectedTraceId = "";
        return;
      }
      state.traces.forEach((trace) => {
        const opt = document.createElement("option");
        opt.value = trace.trace_id;
        opt.textContent = `${trace.title} (${trace.step_count} steps)`;
        els.tracePicker.appendChild(opt);
      });
      let initial = state.traces[0];
      if (preferredTrace) {
        const matched = state.traces.find((t) => {
          const stem = t.filename ? t.filename.replace(/\.json$/i, "") : "";
          return t.trace_id === preferredTrace || t.filename === preferredTrace || stem === preferredTrace;
        });
        if (matched) initial = matched;
      }
      state.selectedTraceId = initial.trace_id;
      els.tracePicker.value = state.selectedTraceId;
      if (initial.query && !els.queryInput.value) {
        els.queryInput.value = initial.query;
      }
    } catch {
      setStatus("error", "Failed to load traces list");
    }
  }

  /* ─── Image & Canvas Geometry ──────────────────────────────────────────── */
  function resizeCanvas() {
    const rect = els.canvasStage.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    els.canvas.width = Math.max(1, Math.floor(rect.width * dpr));
    els.canvas.height = Math.max(1, Math.floor(rect.height * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    renderCanvas();
  }

  function getContentDims() {
    if (state.image) {
      return { w: state.image.naturalWidth, h: state.image.naturalHeight };
    }
    if (state.imageWidth > 0 && state.imageHeight > 0) {
      return { w: state.imageWidth, h: state.imageHeight };
    }
    return { w: 0, h: 0 };
  }

  function fitToView() {
    const rect = els.canvasStage.getBoundingClientRect();
    const dims = getContentDims();
    if (dims.w <= 0 || dims.h <= 0 || rect.width <= 0 || rect.height <= 0) {
      state.view.scale = 1;
      state.view.offsetX = 0;
      state.view.offsetY = 0;
      els.zoomReadout.textContent = "100%";
      renderCanvas();
      return;
    }
    const pad = 28;
    const scaleX = (rect.width - pad * 2) / dims.w;
    const scaleY = (rect.height - pad * 2) / dims.h;
    const scale = Math.min(scaleX, scaleY, 4);
    state.view.scale = Math.max(0.05, scale);
    state.view.offsetX = (rect.width - dims.w * state.view.scale) / 2;
    state.view.offsetY = (rect.height - dims.h * state.view.scale) / 2;
    els.zoomReadout.textContent = `${Math.round(state.view.scale * 100)}%`;
    renderCanvas();
  }

  function loadImageFromUrl(url, fallbackW, fallbackH) {
    state.imageWidth = fallbackW || state.imageWidth;
    state.imageHeight = fallbackH || state.imageHeight;
    if (!url) {
      state.image = null;
      els.canvasEmpty.classList.toggle("hidden", state.steps.length > 0 && state.imageWidth > 0);
      fitToView();
      return;
    }
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      state.image = img;
      state.imageWidth = img.naturalWidth;
      state.imageHeight = img.naturalHeight;
      els.canvasEmpty.classList.add("hidden");
      fitToView();
    };
    img.onerror = () => {
      state.image = null;
      fitToView();
    };
    img.src = url;
  }

  function inferOverlayBounds() {
    let maxX = 0;
    let maxY = 0;
    for (const step of state.steps) {
      const citations = Array.isArray(step.citations) ? step.citations : [];
      for (const c of citations) {
        if (typeof c.x1 === "number") maxX = Math.max(maxX, c.x1);
        if (typeof c.y1 === "number") maxY = Math.max(maxY, c.y1);
        if (Array.isArray(c.polygon)) {
          for (const pt of c.polygon) {
            if (Array.isArray(pt) && pt.length >= 2) {
              maxX = Math.max(maxX, Number(pt[0]) || 0);
              maxY = Math.max(maxY, Number(pt[1]) || 0);
            }
          }
        }
      }
    }
    return { w: maxX > 0 ? Math.ceil(maxX * 1.1) : 1000, h: maxY > 0 ? Math.ceil(maxY * 1.1) : 700 };
  }

  function normalizeCitationType(rawType) {
    const t = String(rawType || "box").toLowerCase();
    if (t.includes("mask") || t.includes("sam") || t.includes("seg")) return "mask";
    if (t.includes("zoom") || t.includes("roi") || t.includes("crop")) return "zoom";
    if (t.includes("som") || t.includes("badge")) return "som";
    return "box";
  }

  function renderCanvas() {
    const rect = els.canvasStage.getBoundingClientRect();
    ctx.clearRect(0, 0, rect.width, rect.height);
    state.hitTargets = [];

    const hasImage = Boolean(state.image);
    const hasCitations = state.steps.some((s) => Array.isArray(s.citations) && s.citations.length > 0);
    if (!hasImage && !hasCitations) {
      els.canvasEmpty.classList.remove("hidden");
      return;
    }
    els.canvasEmpty.classList.add("hidden");

    let dims = getContentDims();
    if (!hasImage && (dims.w <= 0 || dims.h <= 0)) {
      dims = inferOverlayBounds();
      state.imageWidth = dims.w;
      state.imageHeight = dims.h;
    }

    ctx.save();
    ctx.translate(state.view.offsetX, state.view.offsetY);
    ctx.scale(state.view.scale, state.view.scale);

    if (hasImage) {
      ctx.drawImage(state.image, 0, 0);
    } else {
      // Clean coordinate canvas backdrop when replaying a trace without an attached image file
      ctx.fillStyle = "#101622";
      ctx.fillRect(0, 0, dims.w, dims.h);
      ctx.strokeStyle = "#2b3750";
      ctx.lineWidth = 2 / state.view.scale;
      ctx.strokeRect(0, 0, dims.w, dims.h);
    }

    const invScale = 1 / Math.max(0.05, state.view.scale);
    const activeIdx = state.activeStepIndex;

    // Draw inactive steps first, active step on top
    const ordered = [...state.steps].sort((a, b) => {
      const aAct = a.step_index === activeIdx ? 1 : 0;
      const bAct = b.step_index === activeIdx ? 1 : 0;
      return aAct - bAct;
    });

    for (const step of ordered) {
      const citations = Array.isArray(step.citations) ? step.citations : [];
      const isActive = activeIdx === null || step.step_index === activeIdx;
      const alpha = isActive ? 1.0 : 0.28;

      for (const c of citations) {
        const layer = normalizeCitationType(c.type);
        if (!state.layers[layer]) continue;

        const palette = LAYER_COLORS[layer];
        const strokeColor = c.color || palette.stroke;
        ctx.save();
        ctx.globalAlpha = alpha;

        if (Array.isArray(c.polygon) && c.polygon.length >= 3) {
          ctx.beginPath();
          c.polygon.forEach((pt, idx) => {
            const px = Number(pt[0]) || 0;
            const py = Number(pt[1]) || 0;
            if (idx === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          });
          ctx.closePath();
          ctx.fillStyle = palette.fill;
          ctx.fill();
          ctx.strokeStyle = strokeColor;
          ctx.lineWidth = (isActive ? 2.5 : 1.2) * invScale;
          ctx.stroke();

          // Bounding box hit target for polygon
          const xs = c.polygon.map((p) => Number(p[0]) || 0);
          const ys = c.polygon.map((p) => Number(p[1]) || 0);
          state.hitTargets.push({
            stepIndex: step.step_index,
            x0: Math.min(...xs),
            y0: Math.min(...ys),
            x1: Math.max(...xs),
            y1: Math.max(...ys),
          });
        }

        if (typeof c.x0 === "number" && typeof c.y0 === "number" && typeof c.x1 === "number" && typeof c.y1 === "number") {
          const bw = Math.max(1, c.x1 - c.x0);
          const bh = Math.max(1, c.y1 - c.y0);

          if (layer === "mask" && !Array.isArray(c.polygon)) {
            ctx.fillStyle = palette.fill;
            ctx.fillRect(c.x0, c.y0, bw, bh);
          } else if (layer === "zoom") {
            ctx.fillStyle = palette.fill;
            ctx.fillRect(c.x0, c.y0, bw, bh);
            ctx.setLineDash([7 * invScale, 4 * invScale]);
          } else if (layer === "box" && isActive) {
            ctx.fillStyle = palette.fill;
            ctx.fillRect(c.x0, c.y0, bw, bh);
          }

          ctx.strokeStyle = strokeColor;
          ctx.lineWidth = (isActive ? 2.6 : 1.4) * invScale;
          ctx.strokeRect(c.x0, c.y0, bw, bh);
          ctx.setLineDash([]);

          // Label pill
          const labelParts = [];
          const hasSom = layer === "som" || c.som_id !== undefined;
          if (c.label && !(hasSom && c.label.length > 18)) {
            labelParts.push(c.label);
          }
          if (typeof c.score === "number") labelParts.push(c.score.toFixed(2));
          if (labelParts.length > 0 && (isActive || state.view.scale > 0.35)) {
            const rawText = labelParts.join(" ");
            const text = rawText.length > 24 ? `${rawText.slice(0, 23)}…` : rawText;
            const fontSize = Math.max(10, 12) * invScale;
            ctx.font = `600 ${fontSize}px ${getComputedStyle(document.body).fontFamily}`;
            const tw = ctx.measureText(text).width;
            const padX = 5 * invScale;
            const pillH = fontSize + 6 * invScale;
            const pillX = hasSom ? c.x0 + 18 * invScale : c.x0;
            const py = Math.max(0, c.y0 - pillH);
            ctx.fillStyle = palette.badge;
            ctx.fillRect(pillX, py, tw + padX * 2, pillH);
            ctx.fillStyle = "#ffffff";
            ctx.textBaseline = "middle";
            ctx.fillText(text, pillX + padX, py + pillH / 2);
          }

          // SoM numbered circular badge
          if (layer === "som" || c.som_id !== undefined) {
            const badgeText = String(c.som_id !== undefined ? c.som_id : step.step_index);
            const radius = 11 * invScale;
            const cx = c.x0 + radius * 0.6;
            const cy = c.y0 + radius * 0.6;
            ctx.beginPath();
            ctx.arc(cx, cy, radius, 0, Math.PI * 2);
            ctx.fillStyle = LAYER_COLORS.som.badge;
            ctx.fill();
            ctx.strokeStyle = "#ffffff";
            ctx.lineWidth = 1.6 * invScale;
            ctx.stroke();
            ctx.fillStyle = "#ffffff";
            ctx.font = `700 ${11 * invScale}px ${getComputedStyle(document.body).fontFamily}`;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(badgeText, cx, cy);
            ctx.textAlign = "start";
          }

          state.hitTargets.push({
            stepIndex: step.step_index,
            x0: c.x0,
            y0: c.y0,
            x1: c.x1,
            y1: c.y1,
          });
        }

        ctx.restore();
      }
    }

    ctx.restore();
  }

  function screenToImage(clientX, clientY) {
    const rect = els.canvas.getBoundingClientRect();
    const sx = clientX - rect.left;
    const sy = clientY - rect.top;
    return {
      x: (sx - state.view.offsetX) / state.view.scale,
      y: (sy - state.view.offsetY) / state.view.scale,
    };
  }

  function handleZoomAt(factor, centerX, centerY) {
    const prevScale = state.view.scale;
    const nextScale = Math.min(12, Math.max(0.05, prevScale * factor));
    const ratio = nextScale / prevScale;
    state.view.offsetX = centerX - (centerX - state.view.offsetX) * ratio;
    state.view.offsetY = centerY - (centerY - state.view.offsetY) * ratio;
    state.view.scale = nextScale;
    els.zoomReadout.textContent = `${Math.round(nextScale * 100)}%`;
    renderCanvas();
  }

  /* ─── Timeline Rendering & Bidirectional Highlighting ──────────────────── */
  function clearTimeline() {
    state.steps = [];
    state.activeStepIndex = null;
    els.answerBanner.classList.add("hidden");
    els.answerText.textContent = "";
    els.timelineList.innerHTML = "";
    els.timelineList.appendChild(els.timelineEmpty);
    els.timelineEmpty.classList.remove("hidden");
    updateTelemetry(0, 0, 0, 0);
    renderCanvas();
  }

  function selectStep(stepIndex, scrollIntoView = false) {
    state.activeStepIndex = state.activeStepIndex === stepIndex && !scrollIntoView ? null : stepIndex;
    const cards = els.timelineList.querySelectorAll(".step-card[data-step-index]");
    cards.forEach((card) => {
      const idx = Number(card.dataset.stepIndex);
      const isMatch = idx === state.activeStepIndex;
      card.classList.toggle("active", isMatch);
      if (isMatch && scrollIntoView) {
        card.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    });
    renderCanvas();
  }

  function appendStepCard(step) {
    els.timelineEmpty.classList.add("hidden");
    const card = document.createElement("article");
    card.className = "step-card";
    card.dataset.stepIndex = String(step.step_index);

    const head = document.createElement("div");
    head.className = "step-head";

    const badges = document.createElement("div");
    badges.className = "step-badges";

    const num = document.createElement("span");
    num.className = "step-num";
    num.textContent = `#${step.step_index}`;
    badges.appendChild(num);

    const stage = String(step.stage || "ACT").toUpperCase();
    const stageBadge = document.createElement("span");
    stageBadge.className = `stage-badge stage-${stage}`;
    stageBadge.textContent = stage;
    badges.appendChild(stageBadge);

    const meta = document.createElement("span");
    meta.className = "step-meta";
    const metaParts = [];
    if (step.tokens) metaParts.push(`${step.tokens} tok`);
    if (step.usd) metaParts.push(formatUsd(step.usd));
    if (step.latency_ms) metaParts.push(`${Math.round(step.latency_ms)} ms`);
    meta.textContent = metaParts.join(" · ");

    head.appendChild(badges);
    head.appendChild(meta);
    card.appendChild(head);

    if (step.thought) {
      const thought = document.createElement("p");
      thought.className = "step-thought";
      thought.textContent = step.thought;
      card.appendChild(thought);
    }

    const citations = Array.isArray(step.citations) ? step.citations : [];
    if (step.tool_name || citations.length > 0) {
      const toolRow = document.createElement("div");
      toolRow.className = "step-tool-row";
      if (step.tool_name) {
        const tp = document.createElement("span");
        tp.className = "tool-pill";
        tp.textContent = step.tool_name;
        toolRow.appendChild(tp);
      }
      if (citations.length > 0) {
        const cp = document.createElement("span");
        cp.className = "cite-pill";
        cp.textContent = `${citations.length} citation${citations.length === 1 ? "" : "s"}`;
        toolRow.appendChild(cp);
      }
      card.appendChild(toolRow);
    }

    if (step.sandbox_code || step.sandbox_stdout) {
      const details = document.createElement("details");
      details.className = "sandbox-details";
      const summary = document.createElement("summary");
      summary.textContent = "Python Sandbox Verification";
      details.appendChild(summary);

      if (step.sandbox_code) {
        const codePre = document.createElement("pre");
        codePre.textContent = step.sandbox_code;
        details.appendChild(codePre);
      }
      if (step.sandbox_stdout !== null && step.sandbox_stdout !== undefined && step.sandbox_stdout !== "") {
        const outLabel = document.createElement("div");
        outLabel.className = "stdout-label";
        outLabel.textContent = "STDOUT";
        details.appendChild(outLabel);
        const outPre = document.createElement("pre");
        outPre.className = "sandbox-stdout";
        outPre.textContent = step.sandbox_stdout;
        details.appendChild(outPre);
      }
      details.addEventListener("click", (ev) => ev.stopPropagation());
      card.appendChild(details);
    }

    card.addEventListener("click", () => selectStep(step.step_index, false));
    els.timelineList.appendChild(card);
  }

  function appendErrorCard(message) {
    els.timelineEmpty.classList.add("hidden");
    const card = document.createElement("div");
    card.className = "step-card error-card";
    const text = document.createElement("p");
    text.className = "step-thought";
    text.textContent = message;
    card.appendChild(text);
    els.timelineList.appendChild(card);
  }

  /* ─── SSE Stream Runner ────────────────────────────────────────────────── */
  function parseSseBlock(block) {
    let eventName = "message";
    const dataLines = [];
    for (const line of block.split(/\r?\n/)) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (dataLines.length === 0) return null;
    try {
      return { event: eventName, data: JSON.parse(dataLines.join("\n")) };
    } catch {
      return { event: "error", data: { message: "Malformed SSE JSON payload." } };
    }
  }

  async function runStream(options = {}) {
    if (state.streaming && state.abortController) {
      state.abortController.abort();
      return;
    }

    const opts = options && typeof options === "object" && !(options instanceof Event) ? options : {};
    const delayMs = typeof opts.delayMs === "number" ? opts.delayMs : (state.mode === "replay" ? 180 : 0);
    const focusStep = Number.isInteger(opts.focusStep) ? opts.focusStep : null;
    const openSandbox = Boolean(opts.openSandbox);

    const payload = {
      mode: state.mode,
      query: els.queryInput.value.trim(),
      trace_id: state.mode === "replay" ? (els.tracePicker.value || null) : null,
      file_id: state.uploadedFileId,
      replay_delay_ms: state.mode === "replay" ? delayMs : 0,
    };

    if (state.mode === "replay" && !payload.trace_id) {
      setStatus("error", "No trace selected for replay");
      return;
    }

    clearTimeline();
    state.streaming = true;
    state.abortController = new AbortController();
    updateRunButtonLabel();
    setStatus("running", state.mode === "replay" ? `Replaying ${payload.trace_id}...` : `Running ${state.mode}...`);

    let totalSteps = 0;
    let tokens = 0;
    let usd = 0;

    try {
      const res = await fetch("/api/investigate/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: state.abortController.signal,
      });

      if (!res.ok || !res.body) {
        const errBody = await res.text();
        throw new Error(errBody || `HTTP ${res.status}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split(/\r?\n\r?\n/);
        buffer = parts.pop() || "";

        for (const block of parts) {
          const parsed = parseSseBlock(block);
          if (!parsed) continue;
          const { event, data } = parsed;

          if (event === "meta") {
            totalSteps = data.step_count || 0;
            if (data.query) els.queryInput.value = data.query;
            if (data.image_url) {
              loadImageFromUrl(data.image_url, data.image_width, data.image_height);
            } else if (!state.uploadedFileId && data.image_width && data.image_height) {
              state.image = null;
              state.imageWidth = data.image_width;
              state.imageHeight = data.image_height;
              fitToView();
            }
            updateTelemetry(0, totalSteps, 0, 0);
          } else if (event === "step") {
            state.steps.push(data);
            tokens = data.cumulative_tokens !== undefined ? data.cumulative_tokens : tokens + (data.tokens || 0);
            usd = data.cumulative_usd !== undefined ? data.cumulative_usd : usd + (data.usd || 0);
            totalSteps = data.total_steps || Math.max(totalSteps, state.steps.length);
            appendStepCard(data);
            updateTelemetry(state.steps.length, totalSteps, tokens, usd);
            state.activeStepIndex = data.step_index;
            selectStep(data.step_index, true);
          } else if (event === "done") {
            tokens = data.total_tokens !== undefined ? data.total_tokens : tokens;
            usd = data.total_usd !== undefined ? data.total_usd : usd;
            updateTelemetry(state.steps.length, data.step_count || state.steps.length, tokens, usd);
            if (data.final_answer) {
              els.answerText.textContent = data.final_answer;
              els.answerBanner.classList.remove("hidden");
            }
            setStatus("done", `Completed · ${state.steps.length} steps`);
            if (focusStep !== null) {
              selectStep(focusStep, true);
            } else {
              state.activeStepIndex = null;
              els.timelineList.querySelectorAll(".step-card.active").forEach((card) => {
                card.classList.remove("active");
              });
            }
            if (openSandbox) {
              els.timelineList.querySelectorAll(".sandbox-details").forEach((d) => {
                d.open = true;
              });
              const targetCard = focusStep !== null
                ? els.timelineList.querySelector(`.step-card[data-step-index="${focusStep}"]`)
                : els.timelineList.querySelector(".step-card .sandbox-details")?.closest(".step-card");
              if (targetCard) targetCard.scrollIntoView({ behavior: "auto", block: "nearest" });
            }
            fitToView();
          } else if (event === "error") {
            appendErrorCard(data.message || "Stream error occurred.");
            setStatus("error", data.message || "Stream error");
          }
        }
      }
    } catch (err) {
      if (err && err.name === "AbortError") {
        setStatus("", "Stream stopped by user");
      } else {
        const msg = err && err.message ? err.message : "Request failed";
        appendErrorCard(msg);
        setStatus("error", msg);
      }
    } finally {
      state.streaming = false;
      state.abortController = null;
      updateRunButtonLabel();
      pollHealth();
    }
  }

  /* ─── Event Bindings ───────────────────────────────────────────────────── */
  els.modeSwitcher.addEventListener("click", (ev) => {
    const btn = ev.target.closest(".mode-btn");
    if (!btn) return;
    state.mode = btn.dataset.mode;
    els.modeSwitcher.querySelectorAll(".mode-btn").forEach((b) => {
      b.classList.toggle("active", b === btn);
    });
    updateRunButtonLabel();
  });

  els.tracePicker.addEventListener("change", () => {
    state.selectedTraceId = els.tracePicker.value;
    const found = state.traces.find((t) => t.trace_id === state.selectedTraceId);
    if (found && found.query) {
      els.queryInput.value = found.query;
    }
  });

  els.imageUpload.addEventListener("change", async () => {
    const file = els.imageUpload.files && els.imageUpload.files[0];
    if (!file) return;
    const formData = new FormData();
    formData.append("file", file);
    setStatus("running", `Uploading ${file.name}...`);
    try {
      const res = await fetch("/api/upload", { method: "POST", body: formData });
      if (!res.ok) {
        const txt = await res.text();
        throw new Error(txt || `Upload failed (${res.status})`);
      }
      const data = await res.json();
      state.uploadedFileId = data.file_id;
      loadImageFromUrl(data.image_url, data.width, data.height);
      setStatus("done", `Uploaded ${data.filename} (${data.width}×${data.height})`);
    } catch (err) {
      setStatus("error", err && err.message ? err.message : "Upload failed");
    } finally {
      els.imageUpload.value = "";
    }
  });

  els.runBtn.addEventListener("click", runStream);

  els.layerToggles.addEventListener("change", (ev) => {
    const input = ev.target.closest("input[data-layer]");
    if (!input) return;
    state.layers[input.dataset.layer] = input.checked;
    renderCanvas();
  });

  els.zoomInBtn.addEventListener("click", () => {
    const rect = els.canvasStage.getBoundingClientRect();
    handleZoomAt(1.25, rect.width / 2, rect.height / 2);
  });

  els.zoomOutBtn.addEventListener("click", () => {
    const rect = els.canvasStage.getBoundingClientRect();
    handleZoomAt(0.8, rect.width / 2, rect.height / 2);
  });

  els.fitViewBtn.addEventListener("click", fitToView);

  els.canvas.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    const rect = els.canvas.getBoundingClientRect();
    const factor = ev.deltaY < 0 ? 1.12 : 0.89;
    handleZoomAt(factor, ev.clientX - rect.left, ev.clientY - rect.top);
  }, { passive: false });

  els.canvas.addEventListener("mousedown", (ev) => {
    state.isPanning = true;
    state.panMoved = false;
    state.panStartX = ev.clientX - state.view.offsetX;
    state.panStartY = ev.clientY - state.view.offsetY;
    els.canvas.classList.add("panning");
  });

  window.addEventListener("mousemove", (ev) => {
    if (!state.isPanning) return;
    state.panMoved = true;
    state.view.offsetX = ev.clientX - state.panStartX;
    state.view.offsetY = ev.clientY - state.panStartY;
    renderCanvas();
  });

  window.addEventListener("mouseup", (ev) => {
    if (!state.isPanning) return;
    state.isPanning = false;
    els.canvas.classList.remove("panning");

    if (!state.panMoved) {
      // Hit-test clickable citations on the Canvas to jump to citing step
      const pt = screenToImage(ev.clientX, ev.clientY);
      for (let i = state.hitTargets.length - 1; i >= 0; i -= 1) {
        const hit = state.hitTargets[i];
        if (pt.x >= hit.x0 && pt.x <= hit.x1 && pt.y >= hit.y0 && pt.y <= hit.y1) {
          selectStep(hit.stepIndex, true);
          return;
        }
      }
    }
  });

  els.canvas.addEventListener("dblclick", fitToView);
  window.addEventListener("resize", resizeCanvas);

  // Initialize
  (async () => {
    resizeCanvas();
    updateRunButtonLabel();
    pollHealth();
    const params = new URLSearchParams(window.location.search);
    const traceParam = params.get("trace") || "";
    const autoplay = params.get("autoplay") === "1";
    const fast = params.get("fast") === "1";
    const openSandbox = params.get("open_sandbox") === "1";
    const stepRaw = params.get("step");
    const focusStep = stepRaw !== null && /^\d+$/.test(stepRaw) ? Number(stepRaw) : null;
    await loadTraceList(traceParam);
    setInterval(pollHealth, 10000);
    if (autoplay && state.selectedTraceId) {
      runStream({ delayMs: fast ? 0 : 180, focusStep, openSandbox });
    }
  })();
})();
